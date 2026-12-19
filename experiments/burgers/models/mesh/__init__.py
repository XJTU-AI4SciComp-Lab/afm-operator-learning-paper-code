"""Published LSM/MgNO/UNet/HPM/GNOT models with scalar Burgers interfaces."""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .. import external as upstream
from .unet import UNet1d
from .lsm_1d import DoubleConv, Down, Up, OutConv, NeuralSpectralBlock2d
from .mgno_1d import MgNO_NS

from ...protocol import ROOT, read_json


class Coordinates(nn.Module):
    def __init__(self, coordinates):
        super().__init__()
        coordinates = torch.as_tensor(coordinates, dtype=torch.float32).detach().cpu().reshape(-1)
        if coordinates.numel() != 256 or not torch.isfinite(coordinates).all():
            raise ValueError("The fixed Burgers model configurations require 256 finite grid coordinates")
        self.register_buffer("coordinates", coordinates.clone())

    def features(self, state):
        if state.ndim != 3 or state.shape[1:] != (self.coordinates.numel(), 1):
            raise ValueError("Expected scalar normalized state [B,256,1]")
        x = self.coordinates.to(dtype=state.dtype).view(1, -1, 1).expand(state.shape[0], -1, -1)
        sin, cos = torch.sin(2 * math.pi * x), torch.cos(2 * math.pi * x)
        return x, torch.cat((state, sin, cos), dim=-1)


class UNet(Coordinates):
    def __init__(self, coordinates):
        super().__init__(coordinates)
        self.core = UNet1d(in_channels=3, out_channels=1, init_features=32)

    def forward(self, state):
        _, z = self.features(state)
        return self.core(z.transpose(1, 2)).transpose(1, 2)


class MgNO(Coordinates):
    def __init__(self, coordinates):
        super().__init__(coordinates)
        self.core = MgNO_NS(num_layer=5, num_channel_u=32, num_channel_f=3,
                            num_classes=1, num_iteration=[[1,0],[1,0],[1,0],[2,0],[2,0]],
                            bias=True, use_res=False, elementwise_affine=True,
                            mlp_hidden_dim=0, output_dim=1, activation="gelu", grid_size=256)

    def forward(self, state):
        _, z = self.features(state)
        return self.core(z.transpose(1, 2)).transpose(1, 2)


class LSM(Coordinates):
    def __init__(self, coordinates):
        super().__init__(coordinates)
        width = 64
        self.inc = DoubleConv(width, width)
        self.down1 = Down(width, width*2)
        self.down2 = Down(width*2, width*4)
        self.down3 = Down(width*4, width*8)
        self.down4 = Down(width*8, width*8)
        self.up1 = Up(width*16, width*4)
        self.up2 = Up(width*8, width*2)
        self.up3 = Up(width*4, width)
        self.up4 = Up(width*2, width)
        self.outc = OutConv(width, width)
        block = NeuralSpectralBlock2d
        self.process1 = block(width, 12, [1,4], 4)
        self.process2 = block(width*2, 12, [1,4], 4)
        self.process3 = block(width*4, 12, [1,4], 4)
        self.process4 = block(width*8, 12, [1,4], 4)
        self.process5 = block(width*8, 12, [1,4], 4)
        self.fc0 = nn.Linear(4, width)
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, 1)

    @staticmethod
    def spectral(block, x):
        return block(x.unsqueeze(2)).squeeze(2)

    def forward(self, state):
        grid, z = self.features(state)
        x = self.fc0(torch.cat((z, grid), dim=-1)).transpose(1, 2)
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(self.spectral(self.process5, x5), self.spectral(self.process4, x4))
        x = self.up2(x, self.spectral(self.process3, x3))
        x = self.up3(x, self.spectral(self.process2, x2))
        x = self.up4(x, self.spectral(self.process1, x1))
        x = self.outc(x).transpose(1, 2)
        return self.fc2(F.gelu(self.fc1(x)))


class HPM(Coordinates):
    def __init__(self, coordinates):
        super().__init__(coordinates)
        differences = self.coordinates[1:] - self.coordinates[:-1]
        if not torch.allclose(differences, torch.full_like(differences, 1/256), atol=1e-7, rtol=0):
            raise ValueError("The original HPM 1D basis assumes a uniform unit-interval grid")
        basis = upstream.fixed_hpm_basis()
        if basis.shape != (256, 32) or not np.isfinite(basis).all():
            raise RuntimeError("Invalid upstream HPM spectral basis")
        self.core = upstream.hpm_module().Model(space_dim=1, n_hidden=256, n_layers=5,
            n_head=8, freq_num=32, mlp_ratio=1, dropout=0., act="gelu", fun_dim=3,
            out_dim=1, unified_pos=False, spectral_pos_embedding=0, Time_Input=False,
            spectral_embedding=basis)

    def forward(self, state):
        x, z = self.features(state)
        return self.core(x, z)


class GNOT(Coordinates):
    def __init__(self, coordinates):
        super().__init__(coordinates)
        self.core = upstream.gnot_module().GNOT(**read_json(ROOT / "configs/model_specs.json")["gnot"])

    def forward(self, state):
        x, z = self.features(state)
        query = torch.cat((x, z[..., 1:]), dim=-1)
        source = torch.cat((x, z), dim=-1)
        graphs = upstream.PointGraphBatch(query)
        parameters = state.new_empty((state.shape[0], 0))
        output = self.core(graphs, parameters, [source])
        return output.reshape(state.shape[0], state.shape[1], 1)


def build(name, coordinates):
    classes = dict(lsm=LSM, mgno=MgNO, unet=UNet, hpm=HPM, gnot=GNOT)
    if name not in classes:
        raise ValueError(f"Unknown mesh-group model: {name}")
    return classes[name](coordinates)
