"""The Cross3R network.

Cross3R reconstructs one place from 2-6 unposed images of it: a satellite (or aerial orthophoto) view, ground photos
and UAV photos. Every view is encoded by DINOv2 (ViT-L/14 with registers); a 36-block decoder alternates attention
within each view and across all views, with one register-token group for the satellite view and another for the
others, and a Fourier position embedding added to the satellite tokens. A summary of the satellite view is injected
into the other views, and two per-view decoders predict

  local_points  [B, N, H, W, 3]  each view's point map in its own camera frame (OpenCV: x right, y down, z forward);
                                 for the satellite view x, y are its orthographic ground coordinates and z its depth
  camera_poses  [B, N, 4, 4]     camera-to-world transforms in one frame shared by all views
  points        [B, N, H, W, 3]  local_points mapped to that frame
  sat_mpp       [B, N, 1, 1, 1]  model units per pixel of the satellite view (read it at the satellite's index)

in model units. A satellite view of known metres per pixel gives the metric scale: metres per model unit =
(satellite metres per input pixel) / sat_mpp (see cross3r.scale).
"""
import math
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..io import SATELLITE, VIEW_KINDS
from .dinov2.hub.backbones import dinov2_vitl14_reg
from .dinov2.layers import Mlp
from .geometry import homogenize_points
from .layers.attention import FlashAttentionRope
from .layers.block import BlockRope
from .layers.camera_head import CameraHead
from .layers.pos_embed import PositionGetter, RoPE2D
from .layers.transformer_head import LinearPts3d, TransformerDecoder
from .sat_position import FourierEmbedder

# Range of the predicted satellite ground sampling (model units per pixel); a sigmoid maps the head's logit into it
# on a log scale.
SAT_MPP_MIN = 1e-4
SAT_MPP_MAX = 0.05


def _check_satellite_mask(is_satellite, B, N):
    if not torch.is_tensor(is_satellite) or is_satellite.dtype != torch.bool or tuple(is_satellite.shape) != (B, N):
        raise ValueError(f"is_satellite must be a [B, N] = [{B}, {N}] bool tensor (True for satellite views), got "
                         f"{type(is_satellite).__name__} {getattr(is_satellite, 'dtype', None)} "
                         f"{tuple(getattr(is_satellite, 'shape', ()))}")
    return is_satellite


class MultiScaleFusion(nn.Module):
    """Softmax-weighted sum of the features of several decoder layers."""

    def __init__(self, num_layers: int = 4):
        super().__init__()
        self.num_layers = num_layers
        self.gate_logits = nn.Parameter(torch.zeros(num_layers))

    def forward(self, feats):
        assert len(feats) == self.num_layers
        weights = torch.softmax(self.gate_logits, dim=0)
        return sum(w * f for w, f in zip(weights, feats))


class SatelliteInjection(nn.Module):
    """Adds a summary of the satellite view to every other view of the same sample: the mean of the satellite's
    patch tokens, layer-normed, passed through a two-layer MLP and scaled by a learned gate. A sample without a
    satellite view is left unchanged."""

    def __init__(self, dim: int = 2048, num_register: int = 5):
        super().__init__()
        self.num_register = num_register
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.gate = nn.Parameter(torch.ones(1))

    def forward(self, hidden: torch.Tensor, is_satellite: torch.Tensor) -> torch.Tensor:
        BN, S, D = hidden.shape
        B, N = is_satellite.shape
        ph = hidden.view(B, N, S, D)
        sat_w = is_satellite.to(ph.dtype).view(B, N)
        sat_w_sum = sat_w.sum(dim=1, keepdim=True).clamp_min(1.0)
        per_view = ph[:, :, self.num_register:, :].mean(dim=2)  # (B, N, D): mean of the patch tokens
        sat_pooled = (per_view * sat_w.unsqueeze(-1)).sum(dim=1) / sat_w_sum
        injection = self.gate * self.ffn(self.norm(sat_pooled))
        other_mask = (~is_satellite).to(ph.dtype).view(B, N, 1, 1)
        has_sat = is_satellite.any(dim=1).to(ph.dtype).view(B, 1, 1, 1)
        broadcast = injection.view(B, 1, 1, D) * other_mask * has_sat
        return (ph + broadcast).view(BN, S, D)


class Cross3R(nn.Module):
    """The Cross3R network. forward(imgs [B, N, 3, H, W] in [0, 1], is_satellite [B, N] bool) returns the dict of
    the module docstring; H and W must be multiples of 14 (504 x 504 is the default input). Use
    Cross3R.from_pretrained(weights_dir) to load the released weights and predict() to run it on load_view()
    outputs."""

    patch_size = 14

    def __init__(self):
        super().__init__()

        # Encoder
        self.encoder = dinov2_vitl14_reg(pretrained=False)
        del self.encoder.mask_token

        # Positional encoding of the decoder (2D RoPE) and of the satellite tokens (Fourier features)
        self.rope = RoPE2D(freq=100.0)
        self.position_getter = PositionGetter()
        self.sat_pos_embedder = FourierEmbedder(in_dim=2, embed_dim=self.encoder.embed_dim, num_freqs=64, scale=1.5)

        # Decoder: even blocks attend within each view, odd blocks across all views
        dec_embed_dim = 1024
        self.decoder = nn.ModuleList([
            BlockRope(
                dim=dec_embed_dim,
                num_heads=16,
                mlp_ratio=4,
                qkv_bias=True,
                proj_bias=True,
                ffn_bias=True,
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
                act_layer=nn.GELU,
                ffn_layer=Mlp,
                init_values=0.01,
                qk_norm=True,
                attn_class=FlashAttentionRope,
                rope=self.rope
            ) for _ in range(36)])
        self.dec_embed_dim = dec_embed_dim

        # Register tokens: group 0 for satellite views, group 1 for the other views
        num_register_tokens = 5
        self.patch_start_idx = num_register_tokens
        self.register_token = nn.Parameter(torch.zeros(1, 2, num_register_tokens, dec_embed_dim))

        # Decoder layers fused for the heads, and the satellite injection on the decoder output
        self.ms_collect_indices = (8, 17, 26, 34)
        self.ms_fusion = MultiScaleFusion(num_layers=4)
        self.sat_register_inject = SatelliteInjection(dim=2 * dec_embed_dim, num_register=num_register_tokens)

        # Local points
        self.point_decoder = TransformerDecoder(
            in_dim=2 * dec_embed_dim,
            dec_embed_dim=1024,
            dec_num_heads=16,
            out_dim=1024,
            rope=self.rope,
        )
        self.point_head = LinearPts3d(patch_size=14, dec_embed_dim=1024, output_dim=3)

        # Satellite ground sampling (one scalar per view, read for the satellite view)
        self.sat_mpp_head = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )

        # Camera poses
        self.camera_decoder = TransformerDecoder(
            in_dim=2 * dec_embed_dim,
            dec_embed_dim=1024,
            dec_num_heads=16,
            out_dim=512,
            rope=self.rope,
        )
        self.camera_head = CameraHead(dim=512)

        # ImageNet normalisation
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def decode(self, hidden, N, H, W, is_satellite, sat_pos_embed):
        BN, hw, _ = hidden.shape
        B = BN // N
        hidden = hidden.reshape(B * N, hw, -1)

        # register tokens: the satellite group for satellite views, the other group for the rest
        reg_token_sat = self.register_token[:, 0:1].expand(B, N, -1, -1)
        reg_token_other = self.register_token[:, 1:2].expand(B, N, -1, -1)
        mask = is_satellite.to(hidden.device).view(B, N, 1, 1)
        register_token = torch.where(mask, reg_token_sat, reg_token_other)
        register_token = register_token.reshape(B * N, *self.register_token.shape[-2:])

        hidden = torch.cat([register_token, hidden], dim=1)
        hw = hidden.shape[1]

        # satellite position embedding (zero on the register tokens), added to the satellite views only
        pad_zeros = torch.zeros(
            B, self.patch_start_idx, sat_pos_embed.shape[-1],
            device=sat_pos_embed.device, dtype=sat_pos_embed.dtype
        )
        sat_pos_embed = torch.cat([pad_zeros, sat_pos_embed], dim=1)  # (B, hw, dim)
        hidden = hidden.reshape(B, N, hw, -1)
        sat_mask = is_satellite.to(hidden.device).unsqueeze(-1).unsqueeze(-1).float()
        hidden = hidden + sat_mask * sat_pos_embed[:, None, :, :]
        hidden = hidden.reshape(B * N, hw, -1)

        # RoPE positions: patches from 1, the register tokens at 0
        pos = self.position_getter(B * N, H // self.patch_size, W // self.patch_size, hidden.device)
        pos = pos + 1
        pos_special = torch.zeros(B * N, self.patch_start_idx, 2).to(hidden.device).to(pos.dtype)
        pos = torch.cat([pos_special, pos], dim=1)

        ms_collected = []
        for i, blk in enumerate(self.decoder):
            if i % 2 == 0:
                pos = pos.reshape(B * N, hw, -1)
                hidden = hidden.reshape(B * N, hw, -1)
            else:
                pos = pos.reshape(B, N * hw, -1)
                hidden = hidden.reshape(B, N * hw, -1)
            hidden = blk(hidden, xpos=pos)
            if i in self.ms_collect_indices:
                ms_collected.append(hidden.reshape(B * N, hw, -1))
        last_hidden = hidden.reshape(B * N, hw, -1)

        fused = self.ms_fusion(ms_collected)
        return torch.cat([fused, last_hidden], dim=-1), pos.reshape(B * N, hw, -1)

    def forward(self, imgs, is_satellite):
        B, N, _, H, W = imgs.shape
        _check_satellite_mask(is_satellite, B, N)
        if H % self.patch_size or W % self.patch_size:
            raise ValueError(f"image size {H} x {W} is not a multiple of {self.patch_size}")

        imgs = (imgs - self.image_mean) / self.image_std

        patch_h, patch_w = H // 14, W // 14

        # encode by dinov2
        imgs = imgs.reshape(B * N, _, H, W)
        hidden = self.encoder(imgs, is_training=True)
        if isinstance(hidden, dict):
            hidden = hidden["x_norm_patchtokens"]

        # satellite position embedding on the patch grid, coordinates in [-1, 1]
        y_steps = torch.linspace(-1, 1, patch_h, device=hidden.device, dtype=hidden.dtype)
        x_steps = torch.linspace(-1, 1, patch_w, device=hidden.device, dtype=hidden.dtype)
        grid_y, grid_x = torch.meshgrid(y_steps, x_steps, indexing='ij')
        pos_input = torch.stack([grid_x, grid_y], dim=-1)  # (H, W, 2)
        sat_pos_embed = self.sat_pos_embedder(pos_input.unsqueeze(0).expand(B, -1, -1, -1))
        sat_pos_embed = sat_pos_embed.reshape(B, patch_h * patch_w, -1)

        hidden, pos = self.decode(hidden, N, H, W, is_satellite, sat_pos_embed)

        # the satellite summary enters the other views before both per-view decoders
        hidden = self.sat_register_inject(hidden, is_satellite)
        point_hidden = self.point_decoder(hidden, xpos=pos)
        camera_hidden = self.camera_decoder(hidden, xpos=pos)

        with torch.amp.autocast(device_type='cuda', enabled=False):
            point_hidden = point_hidden.float()
            # pinhole views: (x / z, y / z, z) per pixel
            ret = self.point_head([point_hidden[:, self.patch_start_idx:]], (H, W)).reshape(B, N, H, W, -1)
            xy, z = ret.split([2, 1], dim=-1)
            z = F.softplus(z) + 1e-6
            pinhole_points = torch.cat([xy * z, z], dim=-1)

            # satellite views: orthographic, x, y = pixel offset from the image centre times sat_mpp (one scalar
            # per view, regressed from the mean of its tokens), z from the same head as the pinhole views
            mpp_logit = self.sat_mpp_head(
                point_hidden[:, self.patch_start_idx:].mean(dim=1)
            ).reshape(B, N, 1, 1, 1)
            lo, hi = math.log(SAT_MPP_MIN), math.log(SAT_MPP_MAX)
            sat_mpp = torch.exp(lo + (hi - lo) * torch.sigmoid(mpp_logit))

            x_idx = torch.arange(W, device=z.device, dtype=sat_mpp.dtype)
            y_idx = torch.arange(H, device=z.device, dtype=sat_mpp.dtype)
            u = (x_idx + 0.5) / W
            v = (y_idx + 0.5) / H
            grid_v, grid_u = torch.meshgrid(v, u, indexing='ij')
            sat_grid = torch.stack([grid_u, grid_v], dim=-1)  # (H, W, 2)
            wh = torch.tensor([W, H], device=z.device, dtype=sat_mpp.dtype)
            sat_xy_base = (sat_grid - 0.5) * wh  # (H, W, 2), pixels from the image centre
            sat_xy = sat_xy_base[None, None, :, :, :] * sat_mpp  # (B, N, H, W, 2)
            sat_points = torch.cat([sat_xy, z], dim=-1)  # (B, N, H, W, 3)

            mask = is_satellite.to(z.device).view(B, N, 1, 1, 1)
            local_points = torch.where(mask, sat_points, pinhole_points)

            # camera poses (camera-to-world)
            camera_hidden = camera_hidden.float()
            cam_feat = camera_hidden[:, self.patch_start_idx:]  # (B*N, hw, 512)
            camera_poses = self.camera_head(cam_feat, patch_h, patch_w).reshape(B, N, 4, 4)

            points = torch.einsum(
                'bnij, bnhwj -> bnhwi', camera_poses, homogenize_points(local_points)
            )[..., :3]

        return dict(
            points=points,
            local_points=local_points,
            camera_poses=camera_poses,
            sat_mpp=sat_mpp,
        )

    @classmethod
    def from_pretrained(cls, path, device=None):
        """The network with the released weights (a weights folder holding cross3r.safetensors and config.json, or
        the .safetensors file itself), strictly loaded, in eval mode, on device (default: CUDA when available)."""
        from .loader import load_weights

        device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        state = load_weights(path)
        with torch.device(device):
            model = cls()
        model.load_state_dict(state, strict=True)
        return model.eval().requires_grad_(False)

    @property
    def device(self):
        return self.image_mean.device

    @torch.no_grad()
    def predict(self, views, amp=True):
        """Runs the network on one set of views of a place.

        views: a list of (image, info) pairs as returned by cross3r.load_view (image [3, S, S] in [0, 1], info with
        its "kind": "satellite", "ground" or "uav"); all images the same size, at most one satellite view, 2-6 views
        recommended. The satellite view goes first inside the network; the outputs follow the order of views.
        amp: bfloat16 autocast on CUDA (as the weights were evaluated); float32 otherwise.

        Returns a dict of numpy arrays: points [N, S, S, 3], local_points [N, S, S, 3], camera_poses [N, 4, 4]
        (camera-to-world, OpenCV camera axes), sat_mpp [N] (model units per pixel; meaningful for the satellite
        view), images [N, S, S, 3] uint8, and kinds (list of str), infos (list of dict). Units are model units; see
        cross3r.scale for metres.
        """
        if not views:
            raise ValueError("predict needs at least one view")
        images, infos = zip(*views)
        kinds = [info["kind"] for info in infos]
        unknown = sorted(set(kinds) - set(VIEW_KINDS))
        if unknown:
            raise ValueError(f"unknown view kinds {unknown}; use {VIEW_KINDS}")
        if kinds.count(SATELLITE) > 1:
            raise ValueError("at most one satellite view per call")
        if len({tuple(im.shape) for im in images}) != 1:
            raise ValueError(f"all views must have the same size, got {[tuple(im.shape) for im in images]}")
        order = sorted(range(len(views)), key=lambda i: kinds[i] != SATELLITE)  # satellite first, others in order
        x = torch.stack([images[i] for i in order])[None].to(self.device, torch.float32)
        is_sat = torch.tensor([[kinds[i] == SATELLITE for i in order]], dtype=torch.bool, device=self.device)
        use_bf16 = amp and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = self(x, is_sat)
        back = np.argsort(order)
        result = {
            "points": out["points"][0].float().cpu().numpy()[back],
            "local_points": out["local_points"][0].float().cpu().numpy()[back],
            "camera_poses": out["camera_poses"][0].float().cpu().numpy()[back],
            "sat_mpp": out["sat_mpp"][0].float().cpu().numpy().reshape(-1)[back],
        }
        result["images"] = np.stack([(im.permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                                     for im in images])
        result["kinds"] = list(kinds)
        result["infos"] = [dict(info) for info in infos]
        return result
