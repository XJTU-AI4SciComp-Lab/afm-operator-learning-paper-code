"""Data adapters for paired Darcy fields and Burgers trajectories.

Each temporal item is one *complete trajectory*.  The DataLoader batches
complete trajectories and never pre-crops adjacent pairs; the training loop
constructs all valid starts for its configured ``K``.  Darcy is the static
paired-field exception and yields ``x``/``y`` fields.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler
from afm.config import boolean, nonnegative_int, positive_int

from .normalization import FieldNormalizer, fit_darcy_normalization, fit_temporal_normalization, normalization_from_state
from .paths import data_path_label, resolve_data_path


ROOT = Path(__file__).resolve().parents[3]


def resolve_repo_path(path: str | Path, *, repo_root: Path | None = None) -> Path:
    """Compatibility name for the shared data-path resolver."""
    return resolve_data_path(path, repo_root=ROOT if repo_root is None else Path(repo_root))


def resolve_data_paths(config: Mapping[str, Any], *, repo_root: Path | None = None) -> tuple[str, dict[str, Path]]:
    """Resolve exactly one full source or one distinct train/test source pair."""
    data = config.get("data", {})
    single = bool(data.get("file"))
    train, test = bool(data.get("train_file")), bool(data.get("test_file"))
    if single and (train or test):
        raise ValueError("data.file cannot be combined with data.train_file or data.test_file")
    if single:
        mode = "single_file"
        path = resolve_repo_path(data["file"], repo_root=repo_root)
        paths = {"train": path, "test": path}
    elif train and test:
        mode = "paired_files"
        paths = {split: resolve_repo_path(data[f"{split}_file"], repo_root=repo_root) for split in ("train", "test")}
        if paths["train"] == paths["test"] or (paths["train"].exists() and paths["test"].exists() and paths["train"].samefile(paths["test"])):
            raise ValueError("paired files reference the same source and would overlap; use data.file")
    else:
        raise ValueError("provide data.file or both data.train_file and data.test_file")
    if data.get("format", mode) != mode:
        raise ValueError(f"data.format must be {mode!r} for the configured file paths")
    return mode, paths


def _source_shape(path: Path, task: str) -> tuple[int, ...]:
    if not path.is_file():
        raise FileNotFoundError(path)
    if task == "darcy":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping) or not all(torch.is_tensor(payload.get(key)) for key in ("x", "y")):
            raise ValueError(f"Darcy file must contain x/y tensors: {path}")
        shape = tuple(payload["x"].shape)
        if len(shape) != 3 or tuple(payload["y"].shape) != shape:
            raise ValueError(f"Darcy fields must have matching [N,H,W] shape: {path}")
    elif task == "burgers":
        import h5py

        with h5py.File(path, "r") as handle:
            if "tensor" not in handle:
                raise ValueError(f"Burgers file is missing tensor: {path}")
            shape = tuple(handle["tensor"].shape)
        if len(shape) != 3:
            raise ValueError(f"Burgers tensor must have [N,T,W] shape: {path}")
    else:
        raise ValueError(f"unsupported task: {task}")
    if any(value < 1 for value in shape):
        raise ValueError(f"empty data dimension in {path}: {shape}")
    return shape


def _validate_source_grid(config: Mapping[str, Any], shape: tuple[int, ...]) -> None:
    """Check declared dimensions against the complete file, without cropping."""
    task = str(config.get("task", ""))
    data = config.get("data", {})
    if task == "darcy":
        spatial, frames = shape[1:], None
    else:
        spatial, frames = (1, shape[2]), shape[1]
    if frames is not None and "frames" in data:
        declared = positive_int(data["frames"], "data.frames")
        if declared != frames:
            raise ValueError(f"data.frames={declared} differs from source trajectory length {frames}; complete trajectories are not cropped")
    for section in ("data", "model"):
        options = config.get(section, {})
        if not isinstance(options, Mapping):
            raise ValueError(f"{section} must be a mapping")
        if "spatial_shape" not in options:
            continue
        values = options["spatial_shape"]
        if not isinstance(values, (tuple, list)) or len(values) != 2:
            raise ValueError(f"{section}.spatial_shape must contain [height, width]")
        declared_shape = tuple(positive_int(value, f"{section}.spatial_shape[{axis}]") for axis, value in enumerate(values))
        if declared_shape != tuple(spatial):
            raise ValueError(f"{section}.spatial_shape={declared_shape} differs from source spatial shape {tuple(spatial)}")


def resolve_data_splits(config: Mapping[str, Any], *, repo_root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Validate source capacities and return half-open source-file ranges.

    A full file uses the first train samples and the last test samples. Paired
    files use independent prefixes; neither policy moves with training windows.
    """
    task = str(config.get("task", ""))
    data = config.get("data", {})
    mode, paths = resolve_data_paths(config, repo_root=repo_root)
    counts = {split: positive_int(data.get(f"{split}_samples"), f"data.{split}_samples") for split in ("train", "test")}
    if any(count < 1 for count in counts.values()):
        raise ValueError("train_samples and test_samples must be positive")
    shapes = {path: _source_shape(path, task) for path in dict.fromkeys(paths.values())}
    if shapes[paths["train"]][1:] != shapes[paths["test"]][1:]:
        raise ValueError("train/test source shapes disagree outside the sample dimension")
    _validate_source_grid(config, shapes[paths["train"]])
    if mode == "single_file" and sum(counts.values()) > shapes[paths["train"]][0]:
        raise ValueError(f"single-file train/test ranges overlap: requested {sum(counts.values())} samples, available {shapes[paths['train']][0]}")
    root = (ROOT if repo_root is None else Path(repo_root)).resolve()
    if mode == "paired_files" and task == "darcy":
        from .provenance import collect_data_manifest

        collect_data_manifest(config, repo_root=root)
    result = {}
    for split, path in paths.items():
        available = shapes[path][0]
        count = counts[split]
        if count > available:
            raise ValueError(f"{split} requests {count} samples but only {available} are available in {path}")
        start = available - count if split == "test" and mode == "single_file" else 0
        result[split] = {"path": path, "source_path": data_path_label(path, repo_root=root), "format": mode, "split": split, "start": start, "stop": start + count, "count": count, "source_samples": available, "source_shape": list(shapes[path])}
    if mode == "paired_files" and task == "burgers":
        from .coordinates import validate_paired_coordinates

        validate_paired_coordinates(config, repo_root=repo_root, spatial_width=shapes[paths["train"]][-1] if task == "burgers" else None)
    return result


def _attach_split(dataset: Dataset[Any], plan: Mapping[str, Any]) -> Dataset[Any]:
    dataset.source_path = Path(plan["path"])
    dataset.global_start = int(plan["start"])
    dataset.split_metadata = {key: value for key, value in plan.items() if key != "path"}
    return dataset


class DarcyDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, path: Path, count: int, normalizer: FieldNormalizer, start: int = 0) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping) or "x" not in payload or "y" not in payload:
            raise ValueError(f"Darcy file must contain x and y tensors: {path}")
        self.global_start = int(start)
        self.source_path = path
        self.x = payload["x"][start : start + count].to(torch.float32).contiguous()
        self.y = payload["y"][start : start + count].to(torch.float32).contiguous()
        if self.x.shape != self.y.shape or self.x.ndim != 3:
            raise ValueError(f"Darcy fields must have matching [N,H,W] shape, got {self.x.shape} and {self.y.shape}")
        self.normalizer = normalizer
        self.normalization_stats = normalizer.state_dict()

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int]:
        x = self.normalizer.encode_input(self.x[index].unsqueeze(0))
        y = self.normalizer.encode_target(self.y[index].unsqueeze(0))
        # x/y are the canonical names; input/target aliases make the adapter
        # easy to consume by generic training/evaluation code.
        return {"x": x, "y": y, "input": x, "target": y, "index": int(index), "source_index": self.global_start + int(index)}


def _validated_time_values(values: Any, frames: int) -> list[float] | None:
    """Preserve native physical times, with None for files lacking metadata."""
    if values is None:
        return None
    import numpy as np

    array = np.asarray(values)
    if array.ndim > 2 or (array.ndim == 2 and 1 not in array.shape) or np.iscomplexobj(array):
        raise ValueError("time coordinates must be a real vector")
    times = array.astype(np.float64, copy=False).reshape(-1)
    if times.size != frames:
        raise ValueError(f"time coordinates contain {times.size} values, expected {frames} frames")
    if not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError("time coordinates must be finite and strictly increasing")
    return times.tolist()


class _TemporalDataset(Dataset[torch.Tensor]):
    """Base class returning one [T,C,H,W] complete trajectory per item."""

    def __init__(self, count: int, normalizer: FieldNormalizer) -> None:
        self.count = int(count)
        self.normalizer = normalizer
        self.normalization_stats = normalizer.state_dict()

    def __len__(self) -> int:
        return self.count


class BurgersDataset(_TemporalDataset):
    def __init__(self, path: Path, count: int, normalizer: FieldNormalizer, start: int = 0) -> None:
        super().__init__(count, normalizer)
        self.path = path
        self.source_path = path
        self.start = int(start)
        self.global_start = self.start
        self._handle: Any = None
        self._handle_pid: int | None = None
        self.frames: int | None = None
        self.width: int | None = None
        import h5py

        with h5py.File(path, "r") as handle:
            if "tensor" not in handle:
                raise ValueError(f"Burgers file is missing tensor dataset: {path}")
            shape = tuple(handle["tensor"].shape)
            if len(shape) != 3:
                raise ValueError(f"Burgers tensor must have [N,T,W], got {shape}")
            self.frames, self.width = int(shape[1]), int(shape[2])
            self.time_values = _validated_time_values(handle["t-coordinate"][()] if "t-coordinate" in handle else None, self.frames)

    def _dataset(self) -> Any:
        pid = os.getpid()
        if self._handle is None or self._handle_pid != pid:
            import h5py

            # A forked child must open its own HDF5 file, rather than reuse
            # the handle inherited from a parent's optional dataset preview.
            self.close()
            self._handle = h5py.File(self.path, "r")
            self._handle_pid = pid
        return self._handle["tensor"]

    def __getstate__(self) -> dict[str, Any]:
        # Spawn/forkserver serialize the dataset. Open h5py handles cannot be
        # pickled and belong to the current process, so workers open lazily.
        state = self.__dict__.copy()
        state["_handle"] = None
        state["_handle_pid"] = None
        return state

    def __getitem__(self, index: int) -> torch.Tensor:
        value = torch.from_numpy(self._dataset()[self.start + int(index)]).to(torch.float32)
        # [T,W] -> [T,1,1,W]. Keep trajectories intact; no pair cropping here.
        return self.normalizer.encode_input(value[:, None, None, :]).contiguous()

    def close(self) -> None:
        """Release this process's cached file; safe to call repeatedly."""
        handle = getattr(self, "_handle", None)
        self._handle = None
        self._handle_pid = None
        if handle is not None:
            handle.close()

    def __del__(self) -> None:  # pragma: no cover - interpreter cleanup
        # Explicit loader ownership closes files during normal operation.
        # Destruction remains a best-effort fallback during interpreter exit.
        try:
            self.close()
        except Exception:
            pass


def _training_normalizer(config: Mapping[str, Any], task: str, train_path: Path, count: int) -> FieldNormalizer:
    enabled = boolean(config.get("data", {}).get("normalization", True), "data.normalization")
    if not enabled:
        return FieldNormalizer(kind="darcy_pointwise" if task == "darcy" else "temporal_global", enabled=False)
    # Preserve the reference task-specific statistics, fitted only to train.
    if task == "darcy":
        payload = torch.load(train_path, map_location="cpu", weights_only=False)
        return fit_darcy_normalization(payload["x"][:count], payload["y"][:count])
    if task == "burgers":
        import h5py

        with h5py.File(train_path, "r") as handle:
            values = torch.from_numpy(handle["tensor"][:count]).to(torch.float32)
        return fit_temporal_normalization(values)
    raise ValueError(f"unsupported task: {task}")


def build_dataset(config: Mapping[str, Any], split: str = "train", normalizer: FieldNormalizer | None = None, *, repo_root: Path | None = None) -> Dataset[Any]:
    """Build the configured source-file split, without cropping trajectories."""
    task = str(config.get("task", ""))
    data = config.get("data", {})
    if split not in {"train", "test"}:
        raise ValueError("split must be train or test")
    plans = resolve_data_splits(config, repo_root=repo_root)
    if normalizer is None:
        normalizer = _training_normalizer(config, task, plans["train"]["path"], plans["train"]["count"])
    return _dataset_from_plan(task, plans[split], normalizer)


def _dataset_from_plan(task: str, plan: Mapping[str, Any], normalizer: FieldNormalizer) -> Dataset[Any]:
    dataset_type = {"darcy": DarcyDataset, "burgers": BurgersDataset}[task]
    return _attach_split(dataset_type(plan["path"], plan["count"], normalizer, start=plan["start"]), plan)


def _configured_normalizer(config: Mapping[str, Any], normalization: Mapping[str, Any] | None, *, repo_root: Path | None = None, plans: Mapping[str, Any] | None = None) -> FieldNormalizer:
    task = str(config.get("task", ""))
    data = config.get("data", {})
    if normalization is not None:
        normalizer = normalization_from_state(normalization)
        expected = "darcy_pointwise" if task == "darcy" else "temporal_global"
        if normalizer.kind != expected:
            raise ValueError(f"checkpoint normalization kind {normalizer.kind!r} does not match {task}")
        if normalizer.enabled != boolean(data.get("normalization", True), "data.normalization"):
            raise ValueError("checkpoint normalization enabled state does not match config")
        return normalizer
    plans = resolve_data_splits(config, repo_root=repo_root) if plans is None else plans
    return _training_normalizer(config, task, plans["train"]["path"], plans["train"]["count"])


def build_dataloaders(config: Mapping[str, Any], *, normalization: Mapping[str, Any] | None = None, repo_root: Path | None = None) -> tuple[DataLoader[Any], DataLoader[Any]]:
    """Return train/test loaders sharing the train-only normalizer."""
    plans = resolve_data_splits(config, repo_root=repo_root)
    normalizer = _configured_normalizer(config, normalization, repo_root=repo_root, plans=plans)
    train = _dataset_from_plan(str(config["task"]), plans["train"], normalizer)
    test = _dataset_from_plan(str(config["task"]), plans["test"], normalizer)
    training = config.get("training", {})
    batch_size = positive_int(training.get("batch_size", 1), "training.batch_size")
    workers = nonnegative_int(training.get("num_workers", 0), "training.num_workers")
    pin_memory = boolean(training.get("pin_memory", False), "training.pin_memory")
    drop_last = boolean(training.get("drop_last", False), "training.drop_last")
    kwargs = {"batch_size": batch_size, "num_workers": workers, "pin_memory": pin_memory, "persistent_workers": workers > 0}
    # Worker startup must not consume the global RNG used for shuffling and
    # saved by checkpoints. Recreating workers on resume would otherwise
    # change the next epoch's sample order compared with a persistent reset.
    return (
        DataLoader(train, sampler=RandomSampler(train), drop_last=drop_last, generator=torch.Generator().manual_seed(torch.initial_seed()), **kwargs),
        DataLoader(test, shuffle=False, drop_last=False, generator=torch.Generator().manual_seed(torch.initial_seed()), **kwargs),
    )


def build_dataloader(config: Mapping[str, Any], split: str = "train", shuffle: bool | None = None, *, normalization: Mapping[str, Any] | None = None, repo_root: Path | None = None) -> DataLoader[Any]:
    """Build one loader; test normalization is always derived from train data."""
    if split not in {"train", "test"}:
        raise ValueError("split must be train or test")
    plans = resolve_data_splits(config, repo_root=repo_root)
    normalizer = _configured_normalizer(config, normalization, repo_root=repo_root, plans=plans)
    dataset = _dataset_from_plan(str(config["task"]), plans[split], normalizer)
    training = config.get("training", {})
    workers = nonnegative_int(training.get("num_workers", 0), "training.num_workers")
    if shuffle is None:
        shuffle = split == "train"
    return DataLoader(
        dataset,
        batch_size=positive_int(training.get("batch_size", 1), "training.batch_size"),
        sampler=RandomSampler(dataset) if shuffle else None,
        num_workers=workers,
        drop_last=split == "train" and boolean(training.get("drop_last", False), "training.drop_last"),
        pin_memory=boolean(training.get("pin_memory", False), "training.pin_memory"),
        persistent_workers=workers > 0,
        # Keep worker startup separate from checkpoint-restored sampler RNG.
        generator=torch.Generator().manual_seed(torch.initial_seed()),
    )


def close_dataloader(loader: Any) -> None:
    """Release a run-owned loader at the seed/evaluation boundary.

    Persistent workers intentionally survive *epochs*. Once their owning run
    finishes or fails, explicit cleanup prevents delayed frame/GC collection
    from retaining workers and HDF5 files. PyTorch exposes no public loader
    close API; keep its iterator shutdown hook isolated here and covered by
    spawn/partial-iteration regressions. ``None`` and lightweight test doubles
    without resource-owning attributes are harmless.
    """
    iterator = getattr(loader, "_iterator", None)
    dataset = getattr(loader, "dataset", None)
    try:
        if iterator is not None:
            shutdown = getattr(iterator, "_shutdown_workers", None)
            if not callable(shutdown):
                raise RuntimeError("DataLoader iterator has no supported worker shutdown hook")
            shutdown()
            loader._iterator = None
    finally:
        close = getattr(dataset, "close", None)
        if callable(close):
            close()


def temporal_supervision_count(frames: int, k: int, trajectories: int) -> int:
    """Number of scalar-step targets in one complete trajectory epoch."""
    if not 1 <= int(k) <= int(frames) - 1:
        raise ValueError(f"K must be in [1,{frames - 1}], got {k}")
    return int(trajectories) * (int(frames) - int(k)) * int(k)


def rollout_targets(trajectory: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(initials, targets)`` for all valid starts.

    Input is ``[B,T,C,H,W]``. Outputs are ``initials [B,S,C,H,W]`` and
    targets ``[B,S,K,C,H,W]``. The operation only indexes tensors and does not
    detach model predictions; it is therefore safe as a target-construction
    helper for the non-detached rollout loss.
    """
    if trajectory.ndim != 5:
        raise ValueError(f"trajectory must be [B,T,C,H,W], got {tuple(trajectory.shape)}")
    frames = trajectory.shape[1]
    if not 1 <= int(k) <= frames - 1:
        raise ValueError(f"K must be in [1,{frames - 1}], got {k}")
    starts = frames - int(k)
    initials = trajectory[:, :starts]
    targets = torch.stack([trajectory[:, i + 1 : i + 1 + starts] for i in range(int(k))], dim=2)
    # [B,S,K,C,H,W] after stacking along K dimension.
    return initials, targets


__all__ = [
    "FieldNormalizer",
    "DarcyDataset",
    "BurgersDataset",
    "build_dataset",
    "build_dataloader",
    "build_dataloaders",
    "close_dataloader",
    "resolve_repo_path",
    "resolve_data_paths",
    "resolve_data_splits",
    "rollout_targets",
    "temporal_supervision_count",
]
