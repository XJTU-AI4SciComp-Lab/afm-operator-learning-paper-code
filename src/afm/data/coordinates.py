"""Physical coordinate channels, preserving the dataset's sampling offsets.

Burgers prefers its supplied HDF5 coordinates, then recognized source-grid
subsampling metadata. Without either, its explicit convention is cell centers
on the configured domain; this fallback does not claim to reconstruct an
unknown downsampled source grid. NS uses periodic nodes and Darcy keeps its
endpoint-inclusive raw coordinates.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping

import torch

from .loaders import resolve_repo_path, resolve_data_paths


def _domain(data: Mapping[str, Any]) -> tuple[float, float]:
    origin = float(data.get("coordinate_origin", 0.0))
    period = float(data.get("coordinate_period", 1.0))
    if not math.isfinite(origin) or not math.isfinite(period) or period <= 0:
        raise ValueError("coordinate_origin must be finite and coordinate_period positive and finite")
    return origin, period


def _periodic_coordinates(value: torch.Tensor, width: int, origin: float, period: float) -> torch.Tensor:
    value = value.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if value.ndim != 1 or value.numel() != width:
        raise ValueError(f"Burgers x-coordinate must have shape [{width}], got {tuple(value.shape)}")
    if not bool(torch.isfinite(value).all()) or (width > 1 and not bool((value[1:] > value[:-1]).all())):
        raise ValueError("Burgers x-coordinate must be finite and strictly increasing")
    # Period and origin are declared physical-domain properties, never inferred
    # from the first/last supplied sample. In particular, retain sampling offset.
    tolerance = 8 * torch.finfo(value.dtype).eps * period
    if float(value[0]) < origin - tolerance or float(value[-1]) > origin + period + tolerance:
        raise ValueError("Burgers x-coordinate lies outside the configured periodic domain")
    if width > 1 and float(value[-1] - value[0]) >= period - tolerance:
        raise ValueError("Burgers x-coordinate repeats the periodic endpoint")
    return value


def _burgers_source_x(data: Mapping[str, Any], width: int, path: Path | None) -> tuple[torch.Tensor, dict[str, Any]]:
    origin, period = _domain(data)
    if path is not None:
        if not path.is_file():
            raise FileNotFoundError(path)
        import h5py

        if h5py.is_hdf5(path):
            with h5py.File(path, "r") as handle:
                if "x-coordinate" in handle:
                    value = torch.as_tensor(handle["x-coordinate"][:])
                    return _periodic_coordinates(value, width, origin, period), {"source": "hdf5:x-coordinate"}
                metadata = ("source_shape", "space_stride", "sampling")
                if any(key in handle.attrs for key in metadata):
                    if not all(key in handle.attrs for key in metadata):
                        raise ValueError("Burgers coordinate reconstruction requires source_shape, space_stride and sampling metadata")
                    sampling = handle.attrs["sampling"]
                    if isinstance(sampling, bytes):
                        sampling = sampling.decode("utf-8")
                    if str(sampling).replace(" ", "") != "tensor[:,::time_stride,::space_stride]":
                        raise ValueError("unsupported Burgers sampling metadata; supply x-coordinate explicitly")
                    source_shape = tuple(int(v) for v in handle.attrs["source_shape"])
                    stride_value = handle.attrs["space_stride"]
                    stride = int(stride_value)
                    if len(source_shape) != 3 or source_shape[-1] < 1 or stride < 1 or stride != stride_value:
                        raise ValueError("invalid Burgers source_shape or space_stride metadata")
                    source_width = source_shape[-1]
                    indices = torch.arange(0, source_width, stride, dtype=torch.float32)
                    value = origin + period * (indices + 0.5) / source_width
                    return _periodic_coordinates(value, width, origin, period), {
                        "source": "hdf5:source_grid_metadata", "source_width": source_width, "space_stride": stride,
                    }
    sampling = str(data.get("coordinate_sampling", "cell_center"))
    if sampling not in {"cell_center", "periodic_node"}:
        raise ValueError("data.coordinate_sampling must be cell_center or periodic_node")
    offset = 0.5 if sampling == "cell_center" else 0.0
    value = origin + period * (torch.arange(width, dtype=torch.float32) + offset) / width
    return _periodic_coordinates(value, width, origin, period), {"source": "configured_convention", "sampling": sampling}


def _source_coordinates(path: Path) -> dict[str, torch.Tensor]:
    """Read small coordinate arrays only; never load a trajectory for fitting."""
    import h5py

    with h5py.File(path, "r") as handle:
        values = {"time": torch.as_tensor(handle["t-coordinate"][:]).reshape(-1)} if "t-coordinate" in handle else {}
    for name, value in values.items():
        if not value.numel() or not bool(torch.isfinite(value).all()):
            raise ValueError(f"{path}: {name} coordinate must be non-empty and finite")
        if name == "time" and value.numel() > 1 and not bool((value[1:] > value[:-1]).all()):
            raise ValueError(f"{path}: time coordinate must be strictly increasing")
    return values


def validate_paired_coordinates(config: Mapping[str, Any], *, repo_root: Path | None = None, spatial_width: int | None = None) -> dict[str, Any]:
    """Ensure temporal files describe the same spatial/time sampling grid."""
    mode, paths = resolve_data_paths(config, repo_root=repo_root)
    if mode != "paired_files":
        return {"paired": False}
    task = str(config.get("task", ""))
    if task != "burgers":
        return {"paired": True}
    train = _source_coordinates(paths["train"])
    test = _source_coordinates(paths["test"])
    if spatial_width is None:
        import h5py

        with h5py.File(paths["train"], "r") as handle:
            spatial_width = int(handle["tensor"].shape[-1])
    train["x"], _ = _burgers_source_x(config.get("data", {}), spatial_width, paths["train"])
    test["x"], _ = _burgers_source_x(config.get("data", {}), spatial_width, paths["test"])
    if train.keys() != test.keys():
        raise ValueError("train/test coordinate metadata differs: provide matching coordinate arrays in both files")
    for name, values in train.items():
        other = test[name]
        if values.shape != other.shape or not torch.equal(values.to(torch.float64), other.to(torch.float64)):
            raise ValueError(f"train/test {name} coordinates differ")
        if name == "time" and config.get("data", {}).get("frames") is not None and values.numel() != int(config["data"]["frames"]):
            raise ValueError("time coordinate count differs from data.frames")
    return {"paired": True, "checked": sorted(train)}


def _burgers_x(config: Mapping[str, Any], width: int, *, repo_root: Path | None = None) -> tuple[torch.Tensor, dict[str, Any]]:
    data = config.get("data", {})
    if not any(data.get(key) for key in ("file", "train_file", "test_file")):
        return _burgers_source_x(data, width, None)
    mode, paths = resolve_data_paths(config, repo_root=repo_root)
    value, metadata = _burgers_source_x(data, width, paths["train"])
    if mode == "paired_files":
        metadata["paired_coordinates"] = validate_paired_coordinates(config, repo_root=repo_root, spatial_width=width)
    return value, metadata


def build_coordinate_grid(
    config: Mapping[str, Any], spatial_shape: tuple[int, int], options: Mapping[str, Any],
    *, repo_root: Path | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Return cached CPU float32 channels [1,C,H,W] and provenance metadata."""
    height, width = spatial_shape
    if height < 1 or width < 1:
        raise ValueError("coordinate spatial dimensions must be positive")
    kind = str(options.get("type", "grid"))
    if kind in {"grid", "cartesian"}:
        y = torch.linspace(0.0, 1.0, height)
        x = torch.linspace(0.0, 1.0, width)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack((yy, xx)).unsqueeze(0)
        metadata: dict[str, Any] = {"source": "raw_endpoint_grid"}
    else:
        if kind not in {"periodic", "periodic_sin_cos", "sin_cos"}:
            raise ValueError(f"unknown coordinate embedding type: {kind!r}")
        data = config.get("data", {})
        if str(config.get("task", "")) == "burgers":
            x, metadata = _burgers_x(config, width, repo_root=repo_root)
            # Keep the physical vector for line plots before mapping to phase.
            # The sine/cosine channels cannot uniquely recover these positions.
            metadata["x_values"] = x.tolist()
            origin, period = _domain(data)
            x = (x - origin) / period
        else:
            x = torch.arange(width, dtype=torch.float32) / width
            metadata = {"source": "periodic_nodes"}
        y = torch.arange(height, dtype=torch.float32) / height
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        count = max(2, int(options.get("features", 32)))
        channels: list[torch.Tensor] = []
        frequency = 1
        while len(channels) < count:
            phase_x = 2.0 * math.pi * frequency * xx
            channels.extend((phase_x.sin(), phase_x.cos()))
            if len(channels) < count:
                phase_y = 2.0 * math.pi * frequency * yy
                channels.extend((phase_y.sin(), phase_y.cos()))
            frequency += 1
        grid = torch.stack(channels[:count]).unsqueeze(0)
    grid = grid.contiguous()
    # Specify little-endian float32 so this fingerprint survives device moves
    # and CPU architectures. It describes the channels actually seen by lift.
    fingerprint = hashlib.sha256(grid.numpy().astype("<f4", copy=False).tobytes()).hexdigest()
    metadata.update({"type": kind, "shape": list(grid.shape), "sha256": fingerprint})
    return grid, metadata


__all__ = ["build_coordinate_grid", "validate_paired_coordinates"]
