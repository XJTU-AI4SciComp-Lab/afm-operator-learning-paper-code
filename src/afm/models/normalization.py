"""Optional pointwise normalization for the AFM residual branch."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from afm.config import positive_int


class ChannelRMSNorm(nn.Module):
    """RMS over hidden channels at each NCHW point, with a learned gain.

    No statistics are shared across samples, spatial positions or time steps.
    The fixed epsilon and ones initialization match the isolated Pre-RMS trial.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        channels = positive_int(channels, "prenorm.channels")
        self.weight = nn.Parameter(torch.ones(channels))
        self.eps = 1e-6

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 4 or value.shape[1] != self.weight.numel():
            raise ValueError("ChannelRMSNorm requires NCHW with matching hidden channels")
        return (value * torch.rsqrt(value.square().mean(dim=1, keepdim=True) + self.eps)
                * self.weight[None, :, None, None])

    def semantic_spec(self) -> dict[str, Any]:
        return {
            "type": "rms", "axis": "hidden_channels_per_spatial_point",
            "channels": self.weight.numel(), "eps": self.eps,
            "affine": True, "gain_initialization": 1.0,
        }
