"""Read-only HDF5 access, fixed split and train-only population normalization."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from .protocol import data_path, sha256


@dataclass(frozen=True)
class Normalization:
    mean: float
    std: float
    eps: float = 1.0e-5

    def encode(self, value):
        mean = torch.as_tensor(self.mean, device=value.device, dtype=value.dtype)
        scale = torch.as_tensor(self.std, device=value.device, dtype=value.dtype) + self.eps
        return (value - mean) / scale

    def decode(self, value):
        mean = torch.as_tensor(self.mean, device=value.device, dtype=value.dtype)
        scale = torch.as_tensor(self.std, device=value.device, dtype=value.dtype) + self.eps
        return value * scale + mean

    def state_dict(self):
        return {"kind": "temporal_global", "mean": self.mean, "std": self.std, "eps": self.eps,
                "fit": "train_only_population_float64"}

    @classmethod
    def from_state(cls, state):
        if state.get("kind") != "temporal_global" or state.get("fit") != "train_only_population_float64":
            raise ValueError("Unexpected normalization protocol")
        result = cls(float(state["mean"]), float(state["std"]), float(state["eps"]))
        if not all(math.isfinite(x) for x in (result.mean, result.std, result.eps)) or result.std < 0 or result.eps != 1.0e-5:
            raise ValueError("Invalid normalization statistics")
        return result


def fit_normalization(path, count, chunk=128):
    # Parallel-variance merging: double precision, no test data read, no huge float64 allocation.
    total = 0
    mean = 0.0
    m2 = 0.0
    with h5py.File(path, "r") as handle:
        tensor = handle["tensor"]
        for start in range(0, count, chunk):
            value = torch.from_numpy(tensor[start:min(count, start + chunk)]).to(torch.float64)
            if not torch.isfinite(value).all():
                raise ValueError("Non-finite training data")
            n = value.numel()
            local_mean = float(value.mean())
            local_m2 = float((value - local_mean).square().sum())
            delta = local_mean - mean
            new_total = total + n
            m2 += local_m2 + delta * delta * total * n / new_total
            mean += delta * n / new_total
            total = new_total
    if total == 0:
        raise ValueError("Empty normalization fit")
    return Normalization(mean, math.sqrt(m2 / total))


def inspect_data(config, *, hash_file=True):
    path = data_path(config)
    cfg = config["data"]
    with h5py.File(path, "r") as handle:
        if not {"tensor", "x-coordinate", "t-coordinate"}.issubset(handle):
            raise ValueError("HDF5 needs tensor, x-coordinate and t-coordinate")
        shape = tuple(handle["tensor"].shape)
        required = (cfg["train_samples"] + cfg["test_samples"], cfg["frames"], cfg["spatial_points"])
        if shape != required:
            raise ValueError(f"Data shape {shape} differs from {required}; no automatic resampling")
        x = np.asarray(handle["x-coordinate"][:], dtype=np.float32)
        t = np.asarray(handle["t-coordinate"][:], dtype=np.float32)
        if x.shape != (shape[2],) or not np.isfinite(x).all() or x[0] < 0 or x[-1] >= 1:
            raise ValueError("Invalid physical periodic coordinates")
        if not np.allclose(np.diff(x), 1 / shape[2], rtol=0, atol=1e-6):
            raise ValueError("Burgers comparison requires the supplied uniform periodic grid")
        if t.shape != (shape[1],) or not np.isfinite(t).all() or not np.allclose(t, np.arange(shape[1]) * cfg["time_step"], rtol=0, atol=1e-6):
            raise ValueError("Time coordinates do not match the fixed 41-frame task")
    metadata = {"shape": list(shape), "train_indices": [0, cfg["train_samples"]],
                "test_indices": [shape[0] - cfg["test_samples"], shape[0]],
                "x_sha256": hashlib.sha256(x.astype("<f4").tobytes()).hexdigest(),
                "t_sha256": hashlib.sha256(t.astype("<f4").tobytes()).hexdigest()}
    if hash_file:
        metadata["file_sha256"] = sha256(path)
    return torch.from_numpy(x), torch.from_numpy(t), metadata


class Trajectories(Dataset):
    def __init__(self, path, start, stop):
        self.path = str(Path(path).resolve())
        self.start, self.stop = int(start), int(stop)
        self._handle = None

    def __len__(self):
        return self.stop - self.start

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self._handle is None:
            self._handle = h5py.File(self.path, "r")
        absolute = self.start + int(index)
        value = np.asarray(self._handle["tensor"][absolute], dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite trajectory {absolute}")
        return {"trajectory": torch.from_numpy(value).unsqueeze(-1), "index": absolute}

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handle"] = None
        return state

    def close(self):
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __del__(self):
        self.close()


def verify_paper_data(path, digest):
    from .protocol import PROJECT, read_json
    manifest = read_json(PROJECT / "data_manifest.json")
    spec = next(item for item in manifest["sources"] if item["task"] == "burgers")
    if digest != spec["sha256"]:
        from afm.data.fingerprints import matches_arrays
        if not matches_arrays(path, spec):
            raise ValueError("Data differs from the Burgers paper split. See tools/prepare_data.py.")
