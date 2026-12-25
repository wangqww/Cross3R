"""Point filtering: sky segmentation, depth edges, statistical outliers and a crop around the satellite footprint."""
import json

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .io import SATELLITE

SKY_MODEL = "nvidia/segformer-b5-finetuned-ade-640-640"


def _disk(radius):
    r = int(radius)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= r * r


class SkySegmenter:
    """SegFormer-B5 fine-tuned on ADE20K (Hugging Face model SKY_MODEL, downloaded on first use; set HF_ENDPOINT to
    use a mirror): __call__(images uint8 [n, H, W, 3]) -> probability of the class "sky" per pixel, [n, H, W]."""

    _cache = {}

    def __init__(self, device=None, model_id=SKY_MODEL):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        self.torch = torch
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        config = SegformerConfig.from_pretrained(model_id)
        model = SegformerForSemanticSegmentation(config)
        try:
            from huggingface_hub.errors import EntryNotFoundError
        except ImportError:  # huggingface_hub < 0.23
            from huggingface_hub.utils import EntryNotFoundError
        from safetensors.torch import load_file

        try:  # the safetensors file when the repository has one, else the PyTorch file read with weights_only
            state = load_file(hf_hub_download(model_id, "model.safetensors"), device="cpu")
        except EntryNotFoundError:  # not in the repository (or, offline, not in the cache): use the PyTorch file
            state = torch.load(hf_hub_download(model_id, "pytorch_model.bin"), map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        self.model = model.to(self.device).eval()
        labels = {name.lower(): int(index) for name, index in config.label2id.items()}
        self.sky_index = labels["sky"]
        with open(hf_hub_download(model_id, "preprocessor_config.json"), encoding="utf-8") as f:
            pre = json.load(f)
        size = pre.get("size", {"height": 640, "width": 640})
        self.input_size = (int(size.get("height", 640)), int(size.get("width", 640))) if isinstance(size, dict) \
            else (int(size), int(size))
        self.mean = torch.tensor(pre.get("image_mean", [0.485, 0.456, 0.406]), device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(pre.get("image_std", [0.229, 0.224, 0.225]), device=self.device).view(1, 3, 1, 1)

    @classmethod
    def get(cls, device=None):
        key = str(device)
        if key not in cls._cache:
            cls._cache[key] = cls(device)
        return cls._cache[key]

    def __call__(self, images):
        torch = self.torch
        F = torch.nn.functional
        out = []
        with torch.no_grad():
            for image in np.asarray(images):
                H, W = image.shape[:2]
                x = torch.from_numpy(np.ascontiguousarray(image)).to(self.device).permute(2, 0, 1)[None].float() / 255.0
                x = F.interpolate(x, size=self.input_size, mode="bilinear", align_corners=False, antialias=True)
                x = (x - self.mean) / self.std
                logits = self.model(pixel_values=x).logits
                logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
                out.append(logits.softmax(dim=1)[0, self.sky_index].float().cpu().numpy())
        return np.stack(out)


def sky_mask(images, kinds, segmenter=None, threshold=0.5, dilate_px=3, device=None):
    """Sky pixels of the ground and UAV views: bool [N, H, W], True where the sky probability is >= threshold,
    dilated by dilate_px pixels. Satellite views are never segmented and are all False.

    images: uint8 [N, H, W, 3]; kinds: N view kinds; segmenter: a callable images [n, H, W, 3] -> sky probability
    [n, H, W] (default: SkySegmenter, SegFormer-B5 ADE20K)."""
    images = np.asarray(images)
    if len(kinds) != len(images):
        raise ValueError(f"{len(images)} images but {len(kinds)} kinds")
    mask = np.zeros(images.shape[:3], dtype=bool)
    chosen = [i for i, kind in enumerate(kinds) if kind != SATELLITE]
    if not chosen:
        return mask
    segmenter = segmenter if segmenter is not None else SkySegmenter.get(device)
    prob = np.asarray(segmenter(images[chosen]))
    structure = _disk(dilate_px) if dilate_px > 0 else None
    for row, i in enumerate(chosen):
        sky = prob[row] >= threshold
        if structure is not None:
            sky = ndimage.binary_dilation(sky, structure=structure)
        mask[i] = sky
    return mask


def depth_edge(depth, rtol=0.03, kernel_size=3):
    """Depth discontinuities: True where (max - min) of the depth over a kernel_size x kernel_size window exceeds
    rtol times the depth. Pixels with a non-finite or non-positive depth are edges too.
    depth: [H, W] or [N, H, W] (each map filtered on its own)."""
    depth = np.asarray(depth, dtype=np.float64)
    valid = np.isfinite(depth) & (depth > 0)
    filled = np.where(valid, depth, 0.0)
    size = (kernel_size, kernel_size) if depth.ndim == 2 else (1,) * (depth.ndim - 2) + (kernel_size, kernel_size)
    spread = ndimage.maximum_filter(filled, size=size, mode="nearest") - \
        ndimage.minimum_filter(filled, size=size, mode="nearest")
    return ~valid | (spread > rtol * filled)


def remove_outliers(xyz, k=16, std=2.0):
    """Statistical outlier removal: keep (bool [M]) the points whose mean distance to their k nearest neighbours is
    at most the mean of that distance over all points plus std standard deviations."""
    xyz = np.asarray(xyz, dtype=np.float64)
    n = len(xyz)
    if n <= k:
        return np.ones(n, dtype=bool)
    distances, _ = cKDTree(xyz).query(xyz, k=k + 1, workers=-1)
    mean_distance = distances[:, 1:].mean(axis=1)
    return mean_distance <= mean_distance.mean() + std * mean_distance.std()


def crop_to_satellite(xyz, half_width_m, z_range=None):
    """Keep (bool [M]) the points with |x| and |y| at most half_width_m (satellite display frame: origin at the
    satellite image centre, x right, y up) and, when z_range = (z_min, z_max) is given, z inside it."""
    xyz = np.asarray(xyz)
    keep = (np.abs(xyz[:, 0]) <= half_width_m) & (np.abs(xyz[:, 1]) <= half_width_m)
    if z_range is not None:
        keep &= (xyz[:, 2] >= z_range[0]) & (xyz[:, 2] <= z_range[1])
    return keep
