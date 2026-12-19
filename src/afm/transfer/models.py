"""Single-frame NS operators and frozen 32² to 64² Fourier transfer.

The Table 5 baseline follows Li et al., Fourier Neural Operator for
Parametric Partial Differential Equations (ICLR 2021), with the paper's
periodic coordinate channels, width, depth and projection.
"""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from afm.data.coordinates import build_coordinate_grid
from afm.models.afm import SpectralConv2d, _isolated_cpu_seed, build_model


class _Modes(nn.Module):
    """FNO (Li et al.), with two learned rectangles of integer modes."""

    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        shape = (width, width, modes, modes)
        scale = 1 / width**2
        self.weights1 = nn.Parameter(torch.rand(shape, dtype=torch.cfloat) * scale)
        self.weights2 = nn.Parameter(torch.rand(shape, dtype=torch.cfloat) * scale)

    def forward(self, x):
        spectrum = torch.fft.rfft2(x)
        result = torch.zeros_like(spectrum)
        m = self.modes
        for rows, matrix in ((slice(m), self.weights1), (slice(-m, None), self.weights2)):
            result[:, :, rows, :m] = torch.einsum("bihw,iohw->bohw", spectrum[:, :, rows, :m], matrix)
        return torch.fft.irfft2(result, s=x.shape[-2:])


class _FNOBlock(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.spectral = _Modes(width, modes)
        self.local = nn.Conv2d(width, width, 1)

    def forward(self, x):
        return self.spectral(x) + self.local(x)


class FNO(nn.Module):
    """The Table 5 baseline uses ReLU between layers and no batch normalization."""

    def __init__(self, config):
        super().__init__()
        options = config["model"]
        width, hidden = options["channels"], options["projection_channels"]
        modes = options["modes"]
        if not 1 <= modes <= 16:
            raise ValueError("The 32-grid FNO requires 1 to 16 modes per axis")
        self.lift = nn.Conv2d(5, width, 1)
        self.blocks = nn.ModuleList(_FNOBlock(width, modes) for _ in range(options["depth"]))
        self.project = nn.Sequential(nn.Conv2d(width, hidden, 1), nn.ReLU(), nn.Conv2d(hidden, 1, 1))
        for n in (32, 64):
            grid, _ = build_coordinate_grid(config, (n, n), options["coordinate_embedding"])
            self.register_buffer(f"grid_{n}", grid, persistent=False)

    def forward(self, field):
        n = field.shape[-1]
        if n not in (32, 64) or field.shape[-2] != n:
            raise ValueError("Expected a square 32 or 64 grid")
        x = field.unsqueeze(1) if field.ndim == 3 else field
        grid = getattr(self, f"grid_{n}").expand(len(x), -1, -1, -1)
        hidden = self.lift(torch.cat((x, grid), dim=1))
        for i, block in enumerate(self.blocks):
            hidden = block(hidden)
            if i + 1 < len(self.blocks):
                hidden = F.relu(hidden)
        prediction = self.project(hidden)
        return prediction[:, 0] if field.ndim == 3 else prediction


def build_operator(config, seed, device):
    if config["variant"] == "transfer_fno":
        with _isolated_cpu_seed(seed):
            return FNO(config).to(device)
    return build_model(config, device=device, seed=seed)


def fine_kernel(spectral, native):
    """Copy the integer modes, retaining the training scale q = 2k / 32."""
    # The coarse FFT stores rows 0..15 and -16..-1. On the fine grid
    # +16 is distinct from -16. Query that extra row at q_x = 1.
    fine = native.new_zeros(*native.shape[:2], 64, 33)
    fine[:, :, :16, :17] = native[:, :, :16]
    fine[:, :, -16:, :17] = native[:, :, -16:]
    q = spectral.rff_B.new_ones(17, 2)
    q[:, 1] = torch.arange(17, device=q.device) / 16
    phase = 2 * torch.pi * (q @ spectral.rff_B.T)
    features = torch.cat((phase.sin(), phase.cos()), dim=1)
    fine[:, :, 16, :17] = spectral.mix_features(features).permute(1, 2, 0)
    return fine


class _FrozenKernel(SpectralConv2d):
    """Cache the input-independent matrices for the ten forecast steps."""

    def __init__(self, kernel):
        super().__init__()
        self.channels = kernel.shape[0]
        self.height = self.width = kernel.shape[2]
        self.register_buffer("kernel", kernel)

    def _kernel(self):
        return self.kernel


@torch.inference_mode()
def evaluation_models(model, variant):
    """Return operators for native and direct fine-grid prediction."""
    model.eval()
    if variant == "transfer_fno":
        return model, model
    native = deepcopy(model).requires_grad_(False)
    fine = None
    if variant == "transfer_afm":
        fine = deepcopy(model).requires_grad_(False)
        fine.spatial_shape = (64, 64)
        grid, info = build_coordinate_grid({"task": "navier_stokes"}, (64, 64), model.coordinate_options)
        fine.coordinate_grid = grid.to(model.coordinate_grid)
        fine.coordinate_metadata = info
    for i, block in enumerate(model.blocks):
        kernel = block.spectral._kernel()
        native.blocks[i].spectral = _FrozenKernel(kernel)
        if fine is not None:
            fine.blocks[i].spectral = _FrozenKernel(fine_kernel(block.spectral, kernel))
    return native, fine


def periodic_bilinear(coarse):
    """Resample each completed coarse forecast, including the wraparound cells."""
    padded = F.pad(coarse.reshape(-1, 1, 32, 32), (0, 1, 0, 1), mode="circular")
    enlarged = F.interpolate(padded, size=(65, 65), mode="bilinear", align_corners=True)
    return enlarged[:, 0, :64, :64].reshape(*coarse.shape[:-2], 64, 64)
