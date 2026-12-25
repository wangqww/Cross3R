import torch
import torch.nn as nn


class FourierEmbedder(nn.Module):
    """Random Fourier features of 2D coordinates, projected to the token dimension: x -> proj([x, sin(2 pi x B),
    cos(2 pi x B)]) with a fixed Gaussian frequency matrix B (a buffer, stored with the weights)."""

    def __init__(self, in_dim=2, embed_dim=1024, num_freqs=64, scale=10.0):
        super().__init__()
        self.num_freqs = num_freqs
        self.register_buffer("B", torch.randn(in_dim, num_freqs) * scale)
        self.out_dim = num_freqs * 2 + in_dim
        self.proj = nn.Linear(self.out_dim, embed_dim)

    def forward(self, x):
        # x: [Batch, ..., 2] (normalized coords)
        x_proj = (2 * torch.pi * x) @ self.B
        embed = torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)
        embed = torch.cat([x, embed], dim=-1)
        return self.proj(embed)
