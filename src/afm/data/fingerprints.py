"""Verify the arrays consumed by AFM independently of their archive encoding."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def _matches(array: Any, spec: Mapping[str, Any]) -> bool:
    # Only float32 arrays enter the prepared Darcy and Burgers containers.
    if list(array.shape) != spec["shape"] or np.dtype(array.dtype).name != spec["dtype"]:
        return False
    digest = hashlib.sha256()
    for first in range(0, len(array), 32):
        batch = np.ascontiguousarray(array[first:first + 32], dtype="<f4")
        digest.update(batch)
    return digest.hexdigest() == spec["sha256"]


def matches_arrays(path: Path, spec: Mapping[str, Any]) -> bool:
    """Compare field names, shapes, dtypes, and little-endian C-order values."""
    arrays = spec.get("arrays")
    if not arrays:
        return False
    if spec["task"] == "darcy":
        import torch

        saved = torch.load(path, map_location="cpu", weights_only=True)
        return all(key in saved and isinstance(saved[key], torch.Tensor)
                   and _matches(saved[key].numpy(), field)
                   for key, field in arrays.items())
    if spec["task"] == "burgers":
        import h5py

        with h5py.File(path, "r") as saved:
            return all(key in saved and _matches(saved[key], field)
                       for key, field in arrays.items())
    return False
