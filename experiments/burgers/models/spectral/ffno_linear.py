"""Weight-normalized linear projection for F-FNO."""
from torch import nn


def WNLinear(in_features, out_features, bias=True, device=None, dtype=None, wnorm=False):
    layer = nn.Linear(in_features, out_features, bias=bias, device=device, dtype=dtype)
    return nn.utils.weight_norm(layer) if wnorm else layer
