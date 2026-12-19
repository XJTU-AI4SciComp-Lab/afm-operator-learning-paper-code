"""Single-spatial-axis adaptation of official NS ``UNO`` (BSD-2-Clause).

The seven channel transitions, Fourier mode counts, skips, activations and
projection layers match navier_stokes_uno2d.py::UNO.
Its native OperatorBlock_1D supplies the one-dimensional operators. The
one-dimensional helper defaults to normalization, unlike the selected 2-D
NS helper; Normalize=False explicitly preserves the NS architecture.
The common task wrapper supplies [u, sin(2*pi*x), cos(2*pi*x)].
"""

import torch
from torch import nn
from torch.nn import functional as F

from .uno_operators import OperatorBlock_1D


class UNO1d(nn.Module):
    def __init__(self, in_width=3, width=32, pad=0, factor=3 / 4):
        super().__init__()
        self.in_width = in_width
        self.width = width
        self.factor = factor
        self.padding = pad
        self.fc = nn.Linear(self.in_width, self.width // 2)
        self.fc0 = nn.Linear(self.width // 2, self.width)
        self.L0 = OperatorBlock_1D(width, 2 * factor * width, 192, 22, Normalize=False)
        self.L1 = OperatorBlock_1D(2 * factor * width, 4 * factor * width, 128, 14, Normalize=False)
        self.L2 = OperatorBlock_1D(4 * factor * width, 8 * factor * width, 64, 6, Normalize=False)
        self.L3 = OperatorBlock_1D(8 * factor * width, 8 * factor * width, 64, 6, Normalize=False)
        self.L4 = OperatorBlock_1D(8 * factor * width, 4 * factor * width, 128, 6, Normalize=False)
        self.L5 = OperatorBlock_1D(8 * factor * width, 2 * factor * width, 192, 14, Normalize=False)
        self.L6 = OperatorBlock_1D(4 * factor * width, width, 256, 22, Normalize=False)
        self.fc1 = nn.Linear(2 * self.width, 4 * self.width)
        self.fc2 = nn.Linear(4 * self.width, 1)

    def forward(self, x):
        x_fc = F.gelu(self.fc(x))
        x_fc0 = F.gelu(self.fc0(x_fc)).permute(0, 2, 1)
        x_fc0 = F.pad(x_fc0, [self.padding, self.padding])
        D1 = x_fc0.shape[-1]
        x_c0 = self.L0(x_fc0, int(D1 * self.factor))
        x_c1 = self.L1(x_c0, D1 // 2)
        x_c2 = self.L2(x_c1, D1 // 4)
        x_c3 = self.L3(x_c2, D1 // 4)
        x_c4 = torch.cat([self.L4(x_c3, D1 // 2), x_c1], dim=1)
        x_c5 = torch.cat([self.L5(x_c4, int(D1 * self.factor)), x_c0], dim=1)
        x_c6 = torch.cat([self.L6(x_c5, D1), x_fc0], dim=1)
        if self.padding != 0:
            x_c6 = x_c6[..., :-self.padding]
        return self.fc2(F.gelu(self.fc1(x_c6.permute(0, 2, 1))))
