"""Adaptive Frame Modulation for neural operator learning.

The network maps [B, C_in, H, W] to [B, C_out, H, W], keeping the input
spatial grid. Autoregressive tasks call the operator once per forecast step.
"""

from __future__ import annotations

import math
from contextlib import contextmanager, nullcontext
from numbers import Integral, Real
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from afm.config import boolean
from afm.data.coordinates import build_coordinate_grid
from afm.models.normalization import ChannelRMSNorm


def _integer(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return float(value)


@contextmanager
def _isolated_cpu_seed(seed: int):
    """Use the reference component initializer without consuming shuffle RNG."""
    with torch.random.fork_rng(devices=[]):
        # Initializers below build CPU modules. Do not alter CUDA generators:
        # fork_rng(devices=[]) intentionally saves/restores only the CPU RNG.
        torch.random.default_generator.manual_seed(int(seed))
        yield


def _real_half_spectrum(spectrum: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Project rFFT boundary columns onto the spectrum of a real field.

    Interior columns already have an implicit conjugate partner in the
    omitted half-plane. At ky=0 (and ky=W/2 for even W), partners instead
    reside in the stored column: Y[-kx,ky] must equal conj(Y[kx,ky]).
    For Burgers (H=1) this simply removes the DC/Nyquist imaginary parts.

    This is the real linear projection implicit in a full complex inverse
    followed by taking its real part. Apply it explicitly: CUDA C2R kernels
    can otherwise treat invalid boundary imaginary parts differently for
    different transform batches. Concatenation keeps the projection fully
    differentiable and does not mutate a graph-bearing spectrum in place.
    """
    def project_column(column: torch.Tensor) -> torch.Tensor:
        if height == 1:
            return torch.complex(column.real, torch.zeros_like(column.real))
        negative_rows = (-torch.arange(height, device=column.device)) % height
        return (column + column.index_select(-1, negative_rows).conj()) * 0.5

    first = project_column(spectrum[..., 0]).unsqueeze(-1)
    if width % 2:
        return torch.cat((first, spectrum[..., 1:]), dim=-1)
    last = project_column(spectrum[..., -1]).unsqueeze(-1)
    return torch.cat((first, spectrum[..., 1:-1], last), dim=-1)


class PhysicalGatePredictor(nn.Module):
    """Two pointwise layers predict one raw gate per channel and grid point."""

    def __init__(self, channels: int, *, zero_output: bool) -> None:
        super().__init__()
        self.linear1 = nn.Conv2d(channels, 4 * channels, kernel_size=1)
        self.activation = nn.GELU()
        self.linear2 = nn.Conv2d(4 * channels, channels, kernel_size=1)
        if zero_output:
            nn.init.zeros_(self.linear2.weight)
            nn.init.zeros_(self.linear2.bias)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.activation(self.linear1(value)))


class TanhChannelGate(nn.Module):
    """Input-dependent physical gates with the reference initialisations.

    ``random`` keeps the two predictors' default random initialisation and
    uses ``tanh(s)``. ``identity`` zero-initialises their last layers and uses
    ``tanh(1 + s)``: the pre-tanh value starts at one, and the gate starts at
    tanh(1), not one. The fixed offset remains outside the trainable predictor
    so AdamW does not decay it. Both sides see the same branch input
    (the normalized hidden field when Pre-RMSNorm is enabled);
    ``symmetric`` shares one predictor between them.
    """

    def __init__(self, channels: int, init: str = "random", relation: str = "independent", *, seed: int | None = None) -> None:
        super().__init__()
        channels = _integer(channels, "gate.channels")
        if seed is not None:
            seed = _integer(seed, "gate.seed", minimum=0)
        if init not in {"random", "identity"}:
            raise ValueError(f"gate.init must be random or identity, got {init!r}")
        if relation not in {"independent", "symmetric"}:
            raise ValueError(f"gate.relation must be independent or symmetric, got {relation!r}")
        self.init_mode = init
        self.relation = relation
        self.raw_offset = 1.0 if init == "identity" else 0.0
        with nullcontext() if seed is None else _isolated_cpu_seed(seed):
            self.sin = PhysicalGatePredictor(channels, zero_output=init == "identity")
        if relation == "symmetric":
            self.sout = self.sin
        else:
            with nullcontext() if seed is None else _isolated_cpu_seed(seed + 1):
                self.sout = PhysicalGatePredictor(channels, zero_output=init == "identity")

    def semantic_spec(self) -> dict[str, Any]:
        return {
            "parameterization": "input_conditioned_pointwise_v1",
            "init": self.init_mode,
            "relation": self.relation,
            "raw_offset": self.raw_offset,
            "hidden_channels": self.sin.linear1.out_channels,
        }

    def _scale(self, raw: torch.Tensor) -> torch.Tensor:
        return torch.tanh(raw + self.raw_offset)

    def raw_values(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw_in = self.sin(value)
        raw_out = raw_in if self.relation == "symmetric" else self.sout(value)
        return raw_in, raw_out

    def input_scale(self, value: torch.Tensor) -> torch.Tensor:
        return self._scale(self.sin(value))

    def output_scale(self, value: torch.Tensor) -> torch.Tensor:
        return self._scale(self.sout(value))

    def forward(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw_in, raw_out = self.raw_values(value)
        gin = self._scale(raw_in)
        gout = gin if self.relation == "symmetric" else self._scale(raw_out)
        return gin, gout


class SpectralConv2d(nn.Module):
    """Common full-grid Fourier application for generated and direct kernels."""

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 4:
            raise ValueError(f"spectral operator expects [B,C,H,W], got {tuple(value.shape)}")
        _, channels, height, width = value.shape
        if channels != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {channels}")
        if (height, width) != (self.height, self.width):
            raise ValueError(f"spectral grid {(self.height, self.width)} does not match input {(height, width)}")
        spectrum = torch.fft.rfft2(value, norm="ortho")
        response = torch.einsum("bihw,iohw->bohw", spectrum, self._kernel())
        response = _real_half_spectrum(response, height, width)
        return torch.fft.irfft2(response, s=(height, width), norm="ortho")


class MultiExpertSpectralConv2d(SpectralConv2d):
    """Full-grid coordinate-conditioned multi-expert Fourier convolution.

    The Fourier basis remains the native rFFT basis. A fixed random Fourier
    feature map of frequency coordinates feeds expert heads (four by default); a same-
    frequency softmax router mixes the expert channel matrices. ``strength``
    is the per-frequency Frobenius bound used by the radial expert protocol,
    rather than a hidden optimizer temperature.
    """

    def __init__(self, channels: int, experts: int = 4, strength: float = 10.0,
                 modes_h: int = 16, modes_w: int = 16, *, rff_features: int = 32,
                 expert_hidden: int = 32, seed: int = 42) -> None:
        super().__init__()
        experts = _integer(experts, "kernel.count")
        self.channels = _integer(channels, "kernel.channels")
        self.experts = experts
        self.strength = _positive_finite(strength, "kernel.strength")
        self.height = _integer(modes_h, "kernel.height")
        self.width = _integer(modes_w, "kernel.width")
        self.rff_features = _integer(rff_features, "kernel.rff_features")
        self.expert_hidden = _integer(expert_hidden, "kernel.expert_hidden")
        seed = _integer(seed, "kernel.seed", minimum=0)
        frequency_x = 2.0 * torch.fft.fftfreq(self.height)
        frequency_y = 2.0 * torch.fft.rfftfreq(self.width)
        grid_x, grid_y = torch.meshgrid(frequency_x, frequency_y, indexing="ij")
        coordinates = torch.stack((grid_x, grid_y), dim=-1).reshape(-1, 2)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        random_projection = torch.randn(self.rff_features, 2, generator=generator)
        phase = 2.0 * math.pi * (coordinates @ random_projection.T)
        features = torch.cat((phase.sin(), phase.cos()), dim=-1)
        self.register_buffer("rff_B", random_projection)
        self.register_buffer("rff_coordinates", coordinates)
        self.register_buffer("rff_features_grid", features)
        self.trunk = nn.Sequential(nn.Linear(2 * self.rff_features, self.expert_hidden), nn.GELU())
        matrix_size = self.channels * self.channels
        # Each matrix head is an independent Linear(H, C*C). Initializing the
        # packed [E,C*C,H] tensor directly would incorrectly use fan_in=C*C*H.
        # Keep the reference order: trunk, all real heads, all imaginary heads,
        # then router, including the interleaved weight/bias RNG draws.
        real_heads = [nn.Linear(self.expert_hidden, matrix_size) for _ in range(self.experts)]
        self.real_weight = nn.Parameter(torch.stack([head.weight.detach() for head in real_heads]))
        self.real_bias = nn.Parameter(torch.stack([head.bias.detach() for head in real_heads]))
        imag_heads = [nn.Linear(self.expert_hidden, matrix_size) for _ in range(self.experts)]
        self.imag_weight = nn.Parameter(torch.stack([head.weight.detach() for head in imag_heads]))
        self.imag_bias = nn.Parameter(torch.stack([head.bias.detach() for head in imag_heads]))
        self.router = nn.Linear(self.expert_hidden, self.experts)
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)

    def _bound(self, real: torch.Tensor, imag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        squared_norm = real.square().sum(dim=(-1, -2)) + imag.square().sum(dim=(-1, -2))
        # Avoid sqrt(0) in the graph: clamping only its later denominator
        # still gives NaN gradients at zero. The removable singularity has
        # scale=1 and derivative I, independently of the configured strength.
        nonzero = squared_norm > 0
        norm = torch.sqrt(torch.where(nonzero, squared_norm, torch.ones_like(squared_norm)))
        scale = torch.where(nonzero, self.strength * torch.tanh(norm / self.strength) / norm, torch.ones_like(norm))
        return real * scale.unsqueeze(-1).unsqueeze(-1), imag * scale.unsqueeze(-1).unsqueeze(-1)

    def _mix(self, features: torch.Tensor, *, include_raw: bool) -> tuple[torch.Tensor, ...]:
        hidden = self.trunk(features)
        flat_weight_real = self.real_weight.reshape(self.experts * self.channels * self.channels, self.expert_hidden)
        flat_bias_real = self.real_bias.reshape(self.experts * self.channels * self.channels)
        flat_weight_imag = self.imag_weight.reshape(self.experts * self.channels * self.channels, self.expert_hidden)
        flat_bias_imag = self.imag_bias.reshape(self.experts * self.channels * self.channels)
        real = F.linear(hidden, flat_weight_real, flat_bias_real).reshape(-1, self.experts, self.channels, self.channels)
        imag = F.linear(hidden, flat_weight_imag, flat_bias_imag).reshape(-1, self.experts, self.channels, self.channels)
        bounded_real, bounded_imag = self._bound(real, imag)
        alpha = torch.softmax(self.router(hidden), dim=-1)
        weights = alpha.unsqueeze(-1).unsqueeze(-1)
        if include_raw:
            raw = torch.complex(real, imag)
            bounded = torch.complex(bounded_real, bounded_imag)
            mixed = (weights * bounded).sum(dim=1)
        else:
            # The training path needs only the effective matrix. Mix real and
            # imaginary expert entries before creating a complex tensor; do
            # not materialize a complex [Q,E,C,C] bank solely for this sum.
            mixed = torch.complex(
                (weights * bounded_real).sum(dim=1),
                (weights * bounded_imag).sum(dim=1),
            )
        if not include_raw:
            return (mixed,)
        return mixed, bounded.permute(1, 0, 2, 3).contiguous(), alpha, raw.permute(1, 0, 2, 3).contiguous()

    def mix_features(self, features: torch.Tensor) -> torch.Tensor:
        """Evaluate the learned [Q,C,C] matrices on any [Q,2*rff_features] grid."""
        if features.ndim != 2 or features.shape[1] != 2 * self.rff_features:
            raise ValueError(f"Expected [Q,{2 * self.rff_features}] frequency features")
        return self._mix(features, include_raw=False)[0]

    def _components(self, *, include_raw: bool) -> tuple[torch.Tensor, ...]:
        mixed, *details = self._mix(self.rff_features_grid, include_raw=include_raw)
        effective = mixed.reshape(self.height, self.width // 2 + 1, self.channels, self.channels).permute(2, 3, 0, 1).contiguous()
        return effective, *details

    def components(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return effective kernel, bounded experts, router weights and raw experts.

        This no-side-effect diagnostic API is intentionally separate from the
        formal forward path.  The effective kernel is ``[C,C,H,Wf]``; expert
        tensors are ``[E,Q,C,C]`` on the flattened rFFT grid; router weights are
        ``[Q,E]``.  It is intended for evaluation visualizations, not for every
        training step.
        """

        return self._components(include_raw=True)  # type: ignore[return-value]

    def _kernel(self) -> torch.Tensor:
        # Do not materialize raw experts and diagnostic permutations in every
        # training forward.  ``components()`` is reserved for frozen-model
        # diagnostics and explicitly requests those tensors.
        return self._components(include_raw=False)[0]

    def kernel_spec(self) -> dict[str, Any]:
        return {
            "type": "multi_expert",
            "experts": self.experts,
            "strength": self.strength,
            "bound": "expert_frobenius_soft_tanh",
            "rff_features": self.rff_features,
            "expert_hidden": self.expert_hidden,
            "head_initialization": "independent_linear",
        }


class AFMBlock(nn.Module):
    def __init__(self, channels: int, experts: int, strength: float, modes_h: int, modes_w: int, gate_init: str, gate_relation: str, *, seed: int, layer_id: int = 0, rff_features: int = 32, expert_hidden: int = 32, prenorm: bool = False) -> None:
        super().__init__()
        prenorm = boolean(prenorm, "model.prenorm")
        self.gate = TanhChannelGate(channels, init=gate_init, relation=gate_relation, seed=seed + 3000 + 17 * layer_id)
        with _isolated_cpu_seed(seed + 1000 + 17 * layer_id):
            self.spectral = MultiExpertSpectralConv2d(
                channels,
                experts,
                strength,
                modes_h,
                modes_w,
                rff_features=rff_features,
                expert_hidden=expert_hidden,
                seed=seed + layer_id,
            )
        # AFM's block update is a residual pointwise map of the gated
        # spectral response.  Keeping this 1x1 MLP separate from the
        # frequency kernel makes the FFT basis and the physical residual
        # roles explicit and matches the reference AFM block contract.
        with _isolated_cpu_seed(seed + 2000 + 17 * layer_id):
            self.output_mlp = nn.Sequential(
                nn.Conv2d(channels, 4 * channels, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(4 * channels, channels, kernel_size=1),
            )

        # Ones initialization consumes no RNG. Disabled means no Norm module,
        # parameter or arithmetic, preserving the original state/forward path.
        self.pre_rms = ChannelRMSNorm(channels) if prenorm else None

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        branch_input = self.pre_rms(value) if self.pre_rms is not None else value
        gin, gout = self.gate(branch_input)
        spectral = self.spectral(gin * branch_input)
        spectral = gout * spectral
        # Preserve the original, unnormalized residual.
        return value + self.output_mlp(spectral)


class AFMOperator(nn.Module):
    """Shared AFM map, with optional channel Pre-RMSNorm in each block."""

    def __init__(self, config: Mapping[str, Any], *, seed: int | None = None) -> None:
        super().__init__()
        model = config.get("model", config)
        if not isinstance(model, Mapping):
            raise ValueError("model must be a mapping")
        self.prenorm = boolean(model.get("prenorm", False), "model.prenorm")
        self.input_channels = _integer(model.get("input_channels", 1), "model.input_channels")
        self.output_channels = _integer(model.get("output_channels", self.input_channels), "model.output_channels")
        self.width = _integer(model.get("channels", 32), "model.channels")
        self.depth = _integer(model.get("depth", 4), "model.depth")
        spatial_values = model.get("spatial_shape", (64, 64))
        if not isinstance(spatial_values, (tuple, list)) or len(spatial_values) != 2:
            raise ValueError("model.spatial_shape must contain [height, width]")
        spatial = tuple(_integer(v, f"model.spatial_shape[{axis}]") for axis, v in enumerate(spatial_values))
        self.spatial_shape = spatial
        coordinate = model.get("coordinate_embedding", "grid")
        if isinstance(coordinate, str):
            coordinate_options: Mapping[str, Any] = {"type": coordinate}
        else:
            coordinate_options = coordinate or {"type": "grid"}
        if not isinstance(coordinate_options, Mapping):
            raise ValueError("model.coordinate_embedding must be a string or mapping")
        if "features" in coordinate_options:
            _integer(coordinate_options["features"], "model.coordinate_embedding.features", minimum=2)
        self.coordinate_options = dict(coordinate_options)
        self.coordinate_type = str(coordinate_options.get("type", "grid"))
        coordinate_grid, self.coordinate_metadata = build_coordinate_grid(config, spatial, coordinate_options)
        self.register_buffer("coordinate_grid", coordinate_grid)
        self.coordinate_channels = int(coordinate_grid.shape[1])
        kernel = model.get("kernel", {})
        if not isinstance(kernel, Mapping) or kernel.get("type", "multi_expert") != "multi_expert":
            raise ValueError("model.kernel.type must be multi_expert")
        experts = _integer(kernel.get("count", 4), "model.kernel.count")
        strength = _positive_finite(kernel.get("strength", 10.0), "model.kernel.strength")
        gate = model.get("gate", {})
        if not isinstance(gate, Mapping) or gate.get("type", "tanh") != "tanh":
            raise ValueError("model.gate.type must be tanh")
        gate_init = str(gate.get("init", "random"))
        gate_relation = str(gate.get("relation", "independent"))
        padding = _integer(model.get("padding", 0), "model.padding", minimum=0)
        self.padding = padding
        # Padding is appended on the bottom/right and removed after the
        # spectral blocks, as in the validated AFM reference runs.
        padded_h, padded_w = spatial[0] + padding, spatial[1] + padding
        # The formal AFM kernel is generated on the complete rFFT grid.  Do
        # not truncate this to a low-mode rectangle: the coordinate
        # conditioned expert generator must see every frequency retained by
        # ``rfft2``.  ``modes_h``/``modes_w`` are therefore the spatial grid
        # dimensions rather than a number of retained modes.
        modes_h, modes_w = padded_h, padded_w
        default_seed = config.get("seed", (config.get("seeds") or [42])[0])
        self.rff_seed = _integer(default_seed if seed is None else seed, "seed", minimum=0)
        # RFF kernel capacity is independent of the physical coordinate
        # channels appended at the lifting input.
        rff_features = _integer(kernel.get("rff_features", 32), "model.kernel.rff_features")
        expert_hidden = _integer(kernel.get("expert_hidden", 32), "model.kernel.expert_hidden")
        with _isolated_cpu_seed(self.rff_seed + 1):
            self.lift = nn.Conv2d(self.input_channels + self.coordinate_channels, self.width, kernel_size=1)
        self.blocks = nn.ModuleList(
            AFMBlock(
                self.width,
                experts,
                strength,
                modes_h,
                modes_w,
                gate_init,
                gate_relation,
                seed=self.rff_seed,
                layer_id=layer_id,
                rff_features=rff_features,
                expert_hidden=expert_hidden,
                prenorm=self.prenorm,
            )
            for layer_id in range(self.depth)
        )
        with _isolated_cpu_seed(self.rff_seed + 2):
            self.project = nn.Sequential(nn.Conv2d(self.width, 4 * self.width, kernel_size=1), nn.GELU(), nn.Conv2d(4 * self.width, self.output_channels, kernel_size=1))

    def semantic_spec(self) -> dict[str, Any]:
        """Structural and coordinate semantics checked before loading weights."""
        spec = {
            "architecture": "ahpm_reference_projection4_v1",
            "input_channels": self.input_channels,
            "output_channels": self.output_channels,
            "channels": self.width,
            "depth": self.depth,
            "spatial_shape": list(self.spatial_shape),
            "padding": self.padding,
            "projection_hidden": 4 * self.width,
            "rff_seed": self.rff_seed,
            "initialization": "reference_isolated_component_seeds",
            "inverse_fft": {"normalization": "ortho", "real_spectrum": "project_hermitian_boundaries"},
            "coordinates": {key: self.coordinate_metadata[key] for key in ("type", "shape", "sha256")},
            "kernels": [block.spectral.kernel_spec() for block in self.blocks],
        }
        # Do not add even a false key to legacy semantics: old checkpoints
        # compare these dictionaries exactly. Enabled Norm modules record
        # their channel axes, epsilon and affine semantics separately.
        if self.prenorm:
            spec["prenorm"] = {
                "enabled": True, "type": "rms", "placement": "pre_branch",
                "gate_conditioning": "normalized_hidden",
                "spectral_input": "input_gate_times_normalized_hidden",
                "residual": "original_hidden", "extra_head_norm": False,
            }
        return spec

    def _lift_field(self, value: torch.Tensor) -> torch.Tensor:
        coords = self.coordinate_grid.to(device=value.device, dtype=value.dtype)
        hidden = self.lift(torch.cat((value, coords.expand(value.shape[0], -1, -1, -1)), dim=1))
        if self.padding:
            p = self.padding
            hidden = F.pad(hidden, (0, p, 0, p))
        return hidden

    def _project_field(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.padding:
            hidden = hidden[..., : -self.padding, : -self.padding]
        return self.project(hidden)

    def _forward(self, value: torch.Tensor, *, recompute: bool) -> torch.Tensor:
        squeeze_channel = False
        if value.ndim == 3:
            value = value.unsqueeze(1)
            squeeze_channel = self.input_channels == 1
        if value.ndim != 4:
            raise ValueError(f"AFMOperator expects [B,C,H,W] or [B,H,W], got {tuple(value.shape)}")
        if value.shape[1] != self.input_channels:
            raise ValueError(f"expected {self.input_channels} input channels, got {value.shape[1]}")
        height, width = value.shape[-2:]
        if (height, width) != self.spatial_shape:
            raise ValueError(f"input spatial shape {(height, width)} does not match configured {self.spatial_shape}")
        if recompute:
            hidden = checkpoint(self._lift_field, value, use_reentrant=False)
        else:
            hidden = self._lift_field(value)
        for block in self.blocks:
            hidden = checkpoint(block, hidden, use_reentrant=False) if recompute else block(hidden)
        output = checkpoint(self._project_field, hidden, use_reentrant=False) if recompute else self._project_field(hidden)
        return output[:, 0] if squeeze_channel and self.output_channels == 1 else output

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self._forward(value, recompute=False)

    def forward_checkpointed(self, value: torch.Tensor) -> torch.Tensor:
        """Same map and gradients, recomputing block activations in backward.

        Non-reentrant checkpoints preserve the complete autoregressive graph,
        including parameter gradients when the initial data require no grad.
        Each block rebuilds its own frequency kernel during recomputation;
        nothing is cached across steps or optimizer updates. RNG state is
        preserved by PyTorch's checkpoint implementation. Inference bypasses
        checkpoint bookkeeping because there are no backward activations.
        """
        return self._forward(value, recompute=torch.is_grad_enabled())


def build_model(config: Mapping[str, Any], device: str | torch.device | None = None, *, seed: int | None = None) -> AFMOperator:
    """Build using the run's RFF seed, reading coordinate metadata if provided.

    ``seed`` selects both fixed RFF draws and the reference per-component
    parameter seeds. Construction preserves the caller's global RNG state.
    """
    if "ablation" in config:
        from afm.ablations.models import AblationOperator

        model = AblationOperator(config, seed=seed)
    else:
        model = AFMOperator(config, seed=seed)
    if device is not None:
        model = model.to(device)
    return model


__all__ = ["AFMOperator", "TanhChannelGate", "MultiExpertSpectralConv2d", "build_model"]
