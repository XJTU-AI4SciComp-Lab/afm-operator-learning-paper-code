"""Construct a baseline with a [batch, 256, 1] state interface."""
from ..protocol import MODEL_NAMES


def build(name, coordinates):
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown baseline {name!r}")
    if name in {"fno", "ffno", "uno", "amfno", "mwt"}:
        from .spectral import build as factory
    elif name in {"transolver", "linearno", "lno", "oformer"}:
        from .attention import build as factory
    else:
        from .mesh import build as factory
    return factory(name, coordinates)
