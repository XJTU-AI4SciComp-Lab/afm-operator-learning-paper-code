"""Fixed one-step Burgers adapters around pinned upstream attention models."""
from types import SimpleNamespace

import torch
from torch import nn


class _Coordinates(nn.Module):
    def __init__(self, coordinates):
        super().__init__()
        x = torch.as_tensor(coordinates, dtype=torch.float32).detach().clone().reshape(-1)
        if x.numel() < 32 or not torch.isfinite(x).all():
            raise ValueError("Expected finite one-dimensional physical grid with at least 32 points")
        self.register_buffer("coordinates", x)
        self.register_buffer("periodic_features", torch.stack((torch.sin(2 * torch.pi * x), torch.cos(2 * torch.pi * x)), dim=-1))

    def inputs(self, state):
        if state.ndim != 3 or state.shape[1:] != (self.coordinates.numel(), 1):
            raise ValueError(f"Expected [B,{self.coordinates.numel()},1], got {tuple(state.shape)}")
        batch = state.shape[0]
        x = self.coordinates[None, :, None].expand(batch, -1, -1)
        periodic = self.periodic_features[None].expand(batch, -1, -1)
        return x, torch.cat((state, periodic), dim=-1), periodic


class _ReferenceModel(_Coordinates):
    """Keep reference-distance encoding; only its spatial dimension becomes 1D."""
    def __init__(self, coordinates, name):
        super().__init__(coordinates)
        ref = 8 if name == "transolver" else 10
        reference = torch.linspace(0, 1, ref, dtype=self.coordinates.dtype)
        self.register_buffer("reference_distances", (self.coordinates[:, None] - reference[None, :]).abs())
        # Passing prepared reference features through the original non-grid input
        # branch avoids the upstream hard-coded 2D get_grid/.cuda() path. Both
        # original branches concatenate the identical feature tensor before MLP.
        if name == "transolver":
            from .transolver_core import Model
            self.core = Model(space_dim=ref, n_layers=8, n_hidden=256, n_head=8,
                              dropout=0, Time_Input=False, act="gelu", mlp_ratio=1,
                              fun_dim=3, out_dim=1, slice_num=32, ref=ref,
                              unified_pos=False, H=self.coordinates.numel(), W=1)
        else:
            from ..external import linearno_module
            LinearAttentionNeuralOperator = linearno_module().LinearAttentionNeuralOperator
            self.core = LinearAttentionNeuralOperator(
                space_dim=ref, n_layers=8, n_hidden=256, n_head=8,
                dropout=0, Time_Input=False, act="gelu", mlp_ratio=2,
                fun_dim=3, out_dim=1, key_ratio=32, ref=ref,
                unified_pos=False, H=self.coordinates.numel(), W=1,
                args=SimpleNamespace(model="no_temp"))

    def forward(self, state):
        _, features, _ = self.inputs(state)
        positions = self.reference_distances[None].expand(state.shape[0], -1, -1)
        return self.core(positions, features)


class _LNO(_Coordinates):
    def __init__(self, coordinates):
        super().__init__(coordinates)
        from .lno_core import LNO
        self.core = LNO(n_block=8, n_mode=256, n_dim=256, n_head=8, n_layer=2,
                        x_dim=3, y1_dim=4, y2_dim=1,
                        attn="Attention_Vanilla", act="GELU", model_attr={"time": False})

    def forward(self, state):
        x, features, periodic = self.inputs(state)
        return self.core(torch.cat((x, periodic), dim=-1), torch.cat((x, features), dim=-1))


class _OFormer(_Coordinates):
    def __init__(self, coordinates):
        super().__init__(coordinates)
        from .oformer import Encoder1D, PointWiseDecoder1D
        self.encoder = Encoder1D(4, 96, 96, 4, res=self.coordinates.numel())
        self.decoder = PointWiseDecoder1D(96, 1, 3, scale=2, res=self.coordinates.numel())

    def forward(self, state):
        x, _, periodic = self.inputs(state)
        # Original Burgers embedding contains [u,x], and also passes x to the
        # original internal positional/rotary paths. Append the common sin/cos.
        features = torch.cat((state, x, periodic), dim=-1)
        encoded = self.encoder(features, x)
        return self.decoder(encoded, x, x)


def build(name, coordinates):
    """Build the fixed full architecture; accepts [B,N,1] and returns [B,N,1]."""
    if name in ("transolver", "linearno"):
        return _ReferenceModel(coordinates, name)
    factories = {"lno": _LNO, "oformer": _OFormer}
    if name not in factories:
        raise ValueError(f"Unknown attention baseline: {name}")
    return factories[name](coordinates)
