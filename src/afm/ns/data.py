"""Validate and load the ten-frame Navier–Stokes benchmark."""

import hashlib
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.io import loadmat

from afm.data.normalization import FieldNormalizer, fit_temporal_normalization
from afm.data.paths import resolve_data_path


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def project_path(name: str | Path) -> Path:
    return resolve_data_path(name, repo_root=PROJECT_ROOT)


def load_config(path: str | Path = "configs/navier_stokes.yaml") -> dict:
    config = yaml.safe_load(project_path(path).read_text(encoding="utf-8"))
    if (config["history"], config["horizon"], config["model"]["input_channels"],
        config["model"]["output_channels"]) != (10, 10, 10, 1):
        raise ValueError("This experiment requires ten history frames and ten one-frame predictions")
    if config["precision"] != "fp32" or config["amp"] or config["tf32"] or config["model"]["prenorm"]:
        raise ValueError("This experiment requires FP32, with AMP, TF32 and block RMSNorm disabled")
    return config


def load_data(config: dict) -> tuple[torch.Tensor, torch.Tensor, FieldNormalizer]:
    """Return physical [N,T,H,W] splits and train-only scalar statistics."""
    data = config["data"]
    if (data["split"], data["train_samples"], data["test_samples"], data["frames"], data["spatial_shape"]) != (
        "first_train_last_test", 1000, 200, 20, [64, 64],
    ) or data["normalization"] is not True:
        raise ValueError("Expected the normalized 1000/200, 20-frame, 64x64 NS protocol")
    path = project_path(data["file"])
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != data["sha256"]:
        raise ValueError(f"Unexpected NS dataset SHA-256: {digest.hexdigest()}")
    raw = loadmat(path, variable_names=["u", "t"])
    u = raw["u"]
    if u.shape != (1200, 64, 64, 20) or u.dtype != np.float32:
        raise ValueError(f"Unexpected NS field layout or dtype: {u.shape}, {u.dtype}")
    if not np.array_equal(raw["t"].reshape(-1), np.arange(1, 21)):
        raise ValueError("NS saved times must be 1 through 20")

    field = torch.from_numpy(u)
    split = data["train_samples"]
    normalizer = fit_temporal_normalization(field[:split])
    physical = field.permute(0, 3, 1, 2).contiguous()
    return physical[:split], physical[split:], normalizer
