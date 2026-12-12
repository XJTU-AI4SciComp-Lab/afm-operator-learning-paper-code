"""Apply the declared floating-point policy consistently at every entry point."""

from collections.abc import Mapping
from typing import Any

import torch


def configure_runtime(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate FP32/no-AMP and set both TF32 flags without initializing CUDA."""
    precision = config.get("precision", "fp32")
    amp = config.get("amp", False)
    tf32 = config.get("tf32", False)
    if precision != "fp32":
        raise ValueError("precision must be fp32; other precision modes are unsupported")
    if amp is not False:
        raise ValueError("amp must be false; AMP is unsupported")
    if type(tf32) is not bool:
        raise ValueError("tf32 must be a boolean")
    # Validate the entire policy before changing process-wide backend state.
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    return {"precision": precision, "amp": amp, "tf32": tf32}
