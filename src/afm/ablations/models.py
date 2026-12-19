"""Gate and spectral replacements for the Darcy and ten-frame NS studies."""

import math

import torch
from torch import nn

from afm.models.afm import AFMOperator, SpectralConv2d, _isolated_cpu_seed
from .config import EXPERT_COUNTS, variants_for


class UnitGates(nn.Module):
    def forward(self, value):
        ones = torch.ones_like(value)
        return ones, ones

    def semantic_spec(self):
        return {"type": "constant", "input": 1.0, "output": 1.0}


class ReciprocalGates(nn.Module):
    def __init__(self, predictor, *, bounded):
        super().__init__()
        self.predictor = predictor
        self.bounded = bounded

    def forward(self, value):
        log_gate = self.predictor(value)
        if self.bounded:
            log_gate = torch.tanh(log_gate)
        # Preserve the unbounded experiment, including non-finite failures.
        return torch.exp(log_gate), torch.exp(-log_gate)

    def semantic_spec(self):
        return {"type": "exp", "relation": "reciprocal", "log_transform": "tanh" if self.bounded else "identity"}


class FixedRFFGates(nn.Module):
    """Both original MLPs receive the same spatial features across all samples."""

    def __init__(self, gate, shape, padding, *, darcy, features, feature_seed, sigma):
        super().__init__()
        if features != gate.sin.linear1.in_channels or features % 2:
            raise ValueError("Fixed RFF gates require one sine/cosine pair per two channels")
        self.sin, self.sout = gate.sin, gate.sout
        self.darcy = darcy
        generator = torch.Generator().manual_seed(feature_seed)
        projection = torch.randn(features // 2, 2, generator=generator) * sigma
        # Darcy extends the endpoint grid through its padding. NS is periodic.
        axes = [torch.arange(n + padding, dtype=torch.float32) / (n - 1 if darcy else n) for n in shape]
        points = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
        phase = 2 * math.pi * (points @ projection.T)
        values = torch.cat((phase.sin(), phase.cos()), dim=-1).permute(2, 0, 1).unsqueeze(0)
        self.register_buffer("features", values.contiguous())

    def forward(self, value):
        # Retain the two studies' original expansion and reduction order.
        if self.darcy:
            return (torch.tanh(self.sin(self.features).expand_as(value)),
                    torch.tanh(self.sout(self.features).expand_as(value)))
        features = self.features.expand_as(value)
        return torch.tanh(self.sin(features)), torch.tanh(self.sout(features))

    def semantic_spec(self):
        return {"type": "fixed_rff", "coordinates": "extended_endpoints" if self.darcy else "periodic"}


class DirectSpectralConv2d(SpectralConv2d):
    """One unconstrained complex channel matrix per stored rFFT frequency."""

    def __init__(self, spectral, seed):
        super().__init__()
        self.channels = c = spectral.channels
        self.height, self.width = spectral.height, spectral.width
        with _isolated_cpu_seed(seed):
            weight = torch.rand(c, c, self.height, self.width // 2 + 1, dtype=torch.cfloat)
        self.weight = nn.Parameter((1.0 / (c * c)) * weight)

    def _kernel(self):
        return self.weight

    def kernel_spec(self):
        return {"type": "direct_full_rfft", "shape": list(self.weight.shape),
                "initialization": "classic_fno_scaled_complex_uniform", "bound": "none"}


class AblationOperator(AFMOperator):
    """Retain the main model's initialization, removing every unused parameter."""

    def __init__(self, config, *, seed=None):
        spec = config["ablation"]
        variant = spec["variant"]
        if spec.get("version") != 1 or variant not in variants_for(config["task"]):
            raise ValueError(f"Invalid ablation specification {spec!r}")
        super().__init__(config, seed=seed)
        self.ablation = dict(spec)
        for index, block in enumerate(self.blocks):
            if block.spectral.experts != EXPERT_COUNTS.get(variant, 4):
                raise ValueError("Expert count differs from the chosen variant")
            relation = "symmetric" if variant == "symmetric" else "independent"
            if block.gate.relation != relation or block.gate.init_mode != "random":
                raise ValueError("Gate initialization differs from the chosen variant")
            if variant == "nogate":
                block.gate = UnitGates()
            elif variant == "fixed_rff":
                block.gate = FixedRFFGates(block.gate, self.spatial_shape, self.padding,
                                          darcy=config["task"] == "darcy", **spec["fixed_rff"])
            elif variant in {"reciprocal_exp_tanh", "reciprocal_exp"}:
                block.gate = ReciprocalGates(block.gate.sin, bounded=variant == "reciprocal_exp_tanh")
            elif variant == "direct":
                block.spectral = DirectSpectralConv2d(block.spectral, self.rff_seed + 1000 + 17 * index)

    def semantic_spec(self):
        return {**super().semantic_spec(), "ablation": self.ablation}
