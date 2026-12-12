"""Full-file Airfoil reader with fixed, disjoint sample identities."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from afm.config import boolean
from afm.data.normalization import FieldNormalizer, NORMALIZATION_EPS, NORMALIZATION_VERSION
from afm.data.paths import resolve_data_path, data_path_label
from afm.data.provenance import inspect_data_source, reference_sources
from .config import ROOT

FILES = {"X": "NACA_Cylinder_X.npy", "Y": "NACA_Cylinder_Y.npy", "Q": "NACA_Cylinder_Q.npy"}


def source_paths(config, *, repo_root=None):
    root = ROOT if repo_root is None else Path(repo_root)
    directory = resolve_data_path(config["data"]["root"], repo_root=root)
    return {name: directory / filename for name, filename in FILES.items()}


def _close(array):
    mapping = getattr(array, "_mmap", None)
    if mapping is not None:
        mapping.close()


def inspect_sources(config, *, repo_root=None):
    paths = source_paths(config, repo_root=repo_root)
    shapes = {}
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            if value.dtype.kind != "f":
                raise ValueError(f"{name} must contain floating-point values")
            shapes[name] = tuple(value.shape)
        finally:
            _close(value)
    shape = shapes["X"]
    if len(shape) != 3 or shape != shapes["Y"] or shapes["Q"] != (shape[0], 5, *shape[1:]):
        raise ValueError(f"Airfoil requires aligned X/Y [N,H,W], Q [N,5,H,W]: {shapes}")
    if shape[1:] != tuple(config["model"]["spatial_shape"]):
        raise ValueError("source grid must exactly match model.spatial_shape; no cropping or resampling")
    data = config["data"]
    ranges = {"train": (0, data["train_samples"]), "test": (data.get("test_start", 1000), data.get("test_start", 1000) + data["test_samples"])}
    if ranges["train"][1] > ranges["test"][0]:
        raise ValueError("Airfoil train/test ranges overlap")
    if any(not 0 <= start < stop <= shape[0] for start, stop in ranges.values()):
        raise ValueError(f"Airfoil split exceeds {shape[0]} available samples")
    return {"paths": paths, "shapes": shapes, "ranges": ranges, "source_samples": shape[0], "target_channel": 4}


class AirfoilNormalizer(FieldNormalizer):
    """Optional per-input-channel scaling; default is physical values unchanged."""
    def __init__(self, enabled=False, input_stats=None, target_stats=None):
        super().__init__(kind="identity", enabled=enabled, input_stats=input_stats, target_stats=target_stats)
        self.kind = "airfoil_channelwise"
        self._state["kind"] = self.kind


def normalizer_from_state(state: Mapping[str, Any]):
    if state.get("version") != NORMALIZATION_VERSION or state.get("kind") != "airfoil_channelwise":
        raise ValueError("Airfoil requires its own normalization state")
    normalizer = AirfoilNormalizer(boolean(state.get("enabled"), "normalization.enabled"), state["input"], state["target"])
    if normalizer.enabled:
        for side, channels in (("input", 2), ("target", 1)):
            if tuple(torch.as_tensor(state[side]["mean"]).shape) != (channels, 1, 1) or state[side]["eps"] != NORMALIZATION_EPS:
                raise ValueError("invalid Airfoil channel statistics")
    return normalizer


def validate_checkpoint_normalization(payload, requested_config=None):
    config = payload.get("config", {})
    expected = boolean(config.get("data", {}).get("normalization", False), "data.normalization")
    state = normalizer_from_state(payload["normalization"])
    if state.enabled != expected:
        raise ValueError("Airfoil checkpoint normalization flag differs from saved config")
    if requested_config is not None:
        if requested_config.get("task") != "airfoil" or boolean(requested_config["data"].get("normalization", False), "data.normalization") != expected:
            raise ValueError("Airfoil checkpoint task/normalization mismatch")


def fit_normalizer(config, info):
    if not boolean(config["data"].get("normalization", False), "data.normalization"):
        return AirfoilNormalizer()
    statistics = []
    start, stop = info["ranges"]["train"]
    for name in ("X", "Y", "Q"):
        array = np.load(info["paths"][name], mmap_mode="r", allow_pickle=False)
        count, mean, m2 = 0, 0.0, 0.0
        try:
            for first in range(start, stop, 16):
                block = np.asarray(array[first:min(first + 16, stop), 4] if name == "Q" else array[first:min(first + 16, stop)], dtype=np.float64)
                if not np.isfinite(block).all():
                    raise ValueError("non-finite Airfoil training data")
                n, avg = block.size, float(block.mean())
                delta = avg - mean
                m2 += float(np.square(block - avg).sum()) + delta * delta * count * n / (count + n)
                mean += delta * n / (count + n)
                count += n
            statistics.append((mean, (m2 / count) ** 0.5))
        finally:
            _close(array)
    def stats(items):
        return {"mean": torch.tensor([v[0] for v in items], dtype=torch.float32).reshape(-1, 1, 1),
                "std": torch.tensor([v[1] for v in items], dtype=torch.float32).reshape(-1, 1, 1), "eps": NORMALIZATION_EPS}
    return AirfoilNormalizer(True, stats(statistics[:2]), stats(statistics[2:]))


class AirfoilDataset(Dataset):
    def __init__(self, config, split="train", *, normalization=None, repo_root=None):
        if split not in {"train", "test"}:
            raise ValueError("Airfoil only has train/test splits")
        self.info = inspect_sources(config, repo_root=repo_root)
        self.start, self.stop = self.info["ranges"][split]
        self.global_start = self.start
        self.normalizer = fit_normalizer(config, self.info) if normalization is None else normalizer_from_state(normalization)
        if self.normalizer.enabled != config["data"].get("normalization", False):
            raise ValueError("Airfoil normalization flag differs from checkpoint")
        self.normalization_stats = self.normalizer.state_dict()
        root = ROOT if repo_root is None else Path(repo_root)
        self.split_metadata = {"split": split, "start": self.start, "stop": self.stop, "count": self.stop - self.start,
                               "source_samples": self.info["source_samples"], "target_channel": 4,
                               "paths": {k: data_path_label(p, repo_root=root) for k, p in self.info["paths"].items()}}
        self._arrays = {}
        self._pid = None

    def __len__(self):
        return self.stop - self.start

    def _open(self):
        if self._pid != os.getpid():
            self.close()
            try:
                for name, path in self.info["paths"].items():
                    self._arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
                self._pid = os.getpid()
            except BaseException:
                self.close()
                raise

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        self._open()
        source = self.start + index
        xy = torch.from_numpy(np.stack([self._arrays["X"][source], self._arrays["Y"][source]]).astype(np.float32))
        target = torch.from_numpy(np.array(self._arrays["Q"][source, 4], dtype=np.float32, copy=True)).unsqueeze(0)
        if not torch.isfinite(xy).all() or not torch.isfinite(target).all():
            raise ValueError(f"non-finite Airfoil sample {source}")
        return {"input": self.normalizer.encode_input(xy), "target": self.normalizer.encode_target(target),
                "coordinates": xy, "source_index": source}

    def close(self):
        for array in self._arrays.values():
            _close(array)
        self._arrays = {}
        self._pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_arrays"], state["_pid"] = {}, None
        return state

    def __del__(self):
        if hasattr(self, "_arrays"):
            self.close()


def build_loader(config, split="train", *, normalization=None, repo_root=None):
    dataset = AirfoilDataset(config, split, normalization=normalization, repo_root=repo_root)
    training = config["training"]
    workers = training.get("num_workers", 0)
    return DataLoader(dataset, batch_size=training["batch_size"], sampler=RandomSampler(dataset) if split == "train" else None,
                      num_workers=workers, pin_memory=training.get("pin_memory", False), drop_last=False,
                      persistent_workers=workers > 0, generator=torch.Generator().manual_seed(torch.initial_seed()))


def collect_manifest(config, *, repo_root=None):
    root = ROOT if repo_root is None else Path(repo_root)
    info = inspect_sources(config, repo_root=root)
    references = reference_sources(root)
    sources = []
    for name, path in info["paths"].items():
        record = inspect_data_source(path, repo_root=root, references=references)
        record.update(component=name, shape=list(info["shapes"][name]))
        if record["verification"] == "mismatch":
            raise ValueError(f"data fingerprint mismatch: {path}")
        sources.append(record)
    return {"schema_version": 1, "task": "airfoil", "sources": sources,
            "ranges": {key: list(value) for key, value in info["ranges"].items()}, "target_channel": 4}


def manifest_identity(manifest):
    return {"sources": {v["component"]: (v["sha256"], v["shape"]) for v in manifest["sources"]},
            "ranges": manifest["ranges"], "target_channel": manifest["target_channel"]}
