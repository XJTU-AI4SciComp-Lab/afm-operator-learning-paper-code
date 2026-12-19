"""Burgers interfaces around audited upstream spectral operator code.

Inputs and outputs are normalized scalar states with shape [B, N, 1].
"""
import torch
from torch import nn


class SpectralTaskAdapter(nn.Module):
    def __init__(self, name, core, coordinates):
        super().__init__()
        self.name = name
        self.core = core
        self.register_buffer("coordinates", coordinates.detach().clone().to(torch.float32))

    def forward(self, state):
        if state.ndim != 3 or state.shape[1:] != (self.coordinates.numel(), 1):
            raise ValueError("Expected normalized scalar state [B, N, 1] on the configured grid")
        x = self.coordinates.to(dtype=state.dtype).view(1, -1, 1).expand(state.shape[0], -1, -1)
        phase = 2 * torch.pi * x
        z = torch.cat((state, phase.sin(), phase.cos()), dim=-1)
        if self.name in ("fno", "ffno"):
            output = self.core(torch.cat((z, x), dim=-1))
            if self.name == "ffno":
                output = output["forecast"]
        elif self.name == "amfno":
            output = self.core(z, grid=x)
        else:
            output = self.core(z)
        # Original MWT1d squeezes all singleton dimensions, including B=1.
        return output.reshape(state.shape[0], state.shape[1], 1)


def build(name: str, coordinates: torch.Tensor) -> nn.Module:
    """Build the frozen formal architecture; no training or file writes."""
    coordinates = torch.as_tensor(coordinates, dtype=torch.float32)
    if coordinates.ndim != 1 or coordinates.numel() != 256:
        raise ValueError("This frozen Burgers design requires a one-dimensional 256-point grid")
    if not torch.isfinite(coordinates).all():
        raise ValueError("Coordinates must be finite")
    if name == "fno":
        from .fno_core import FNO1d
        core = FNO1d(modes=16, width=64)
    elif name == "ffno":
        from .ffno_core import FNOFactorized1DBlock
        core = FNOFactorized1DBlock(
            modes=16, width=64, input_dim=4, n_layers=24,
            share_weight=True, share_fork=False, factor=4,
            ff_weight_norm=True, n_ff_layers=2, gain=0.1,
            dropout=0.0, in_dropout=0.0, layer_norm=False,
            use_fork=False, mode="full",
        )
    elif name == "uno":
        from .uno_core import UNO1d
        core = UNO1d(in_width=3, width=32, pad=0, factor=0.75)
    elif name == "amfno":
        from ..external import amfno_module
        FNO1dMLP = amfno_module().FNO1dMLP
        core = FNO1dMLP(width=32, n1=32, padding=0, input_dim=3,
                        output_dim=1, mlp_dropout=0.0, H=coordinates.numel())
    elif name == "mwt":
        from ..external import mwt_module
        MWT1d = mwt_module().MWT1d
        core = MWT1d(ich=3, k=4, alpha=10, c=16, nCZ=2, L=0,
                     base="legendre", initializer=nn.init.xavier_normal_)
    else:
        raise ValueError(f"Unknown spectral baseline: {name}")
    return SpectralTaskAdapter(name, core, coordinates)
