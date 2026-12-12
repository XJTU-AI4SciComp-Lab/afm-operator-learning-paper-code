"""Portable checkpoint and random-state serialization."""

from __future__ import annotations

import hashlib
import random
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from afm.config import boolean
from afm.utils.io import atomic_replace


CHECKPOINT_FORMAT = "ahpm-repro"


def _gate_semantics(model: torch.nn.Module) -> dict[str, Any]:
    """Record gates, architecture, kernel and coordinates for safe restoration."""

    return {
        name: module.semantic_spec()
        for name, module in model.named_modules()
        if callable(getattr(module, "semantic_spec", None))
    }


def validate_prenorm_compatibility(
    model: torch.nn.Module,
    recorded_config: Mapping[str, Any],
    requested_config: Mapping[str, Any] | None = None,
) -> None:
    """Check saved/requested/actual structure before restoring any state.

    Missing prenorm is the original disabled model, not a wildcard. Keep
    this independent of the semantic dictionary so a mismatched request
    cannot be hidden by constructing the model from the saved config.
    """
    def setting(config: Mapping[str, Any], label: str) -> bool:
        if not isinstance(config, Mapping):
            raise ValueError(f"{label}.model must be a mapping")
        # build_model also accepts a bare model dictionary. Only an explicit
        # non-task config may use that form; a task-root flag is not a model
        # switch and must not bypass a missing model section.
        model_config = config.get("model", config if "task" not in config else {})
        if not isinstance(model_config, Mapping):
            raise ValueError(f"{label}.model must be a mapping")
        return boolean(model_config.get("prenorm", False), f"{label}.model.prenorm")

    recorded = setting(recorded_config, "checkpoint")
    actual = boolean(getattr(model, "prenorm", False), "model.prenorm")
    if actual != recorded:
        raise ValueError("checkpoint model.prenorm setting does not match the constructed model")
    if requested_config is not None and setting(requested_config, "requested") != recorded:
        raise ValueError("checkpoint model.prenorm setting does not match the requested config")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def random_state(*, device: torch.device | str | None = None) -> dict[str, Any]:
    state: dict[str, Any] = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
        selected = None if device is None else torch.device(device)
        if selected is not None and selected.type == "cuda":
            state["cuda_device_index"] = torch.cuda.current_device() if selected.index is None else selected.index
    return state


def restore_random_state(state: dict[str, Any], *, device: torch.device | str | None = None,
                         source_device: torch.device | str | None = None) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # ``load_last(..., device='cuda')`` maps every tensor in the payload to
    # CUDA, but PyTorch's default RNG setter requires a CPU ByteTensor.
    torch_state = state["torch"]
    if isinstance(torch_state, torch.Tensor):
        torch_state = torch_state.detach().cpu()
    torch.set_rng_state(torch_state)
    selected = None if device is None else torch.device(device)
    if selected is not None and selected.type != "cuda":
        return  # A CPU restore must not initialize or mutate any CUDA generator.
    if torch.cuda.is_available() and "cuda" in state:
        cuda_states = state["cuda"]
        count = torch.cuda.device_count()
        # A checkpoint can have more visible GPUs than the receiving machine.
        # set_rng_state_all would index nonexistent default_generators in that case.
        for index, item in enumerate(cuda_states[:count]):
            value = item.detach().cpu() if isinstance(item, torch.Tensor) else item
            torch.cuda.set_rng_state(value, index)
        if selected is not None and cuda_states:
            source = None if source_device in (None, "auto") else torch.device(source_device)
            legacy_index = source.index if source is not None and source.type == "cuda" and source.index is not None else 0
            source_index = state.get("cuda_device_index", legacy_index)
            if type(source_index) is not int or not 0 <= source_index < len(cuda_states):
                raise ValueError("checkpoint CUDA RNG device index is invalid")
            target_index = torch.cuda.current_device() if selected.index is None else selected.index
            value = cuda_states[source_index]
            torch.cuda.set_rng_state(value.detach().cpu() if isinstance(value, torch.Tensor) else value, target_index)


def _validate_normalization(payload: dict[str, Any], requested_config: dict[str, Any] | None = None) -> None:
    if payload.get("config", {}).get("task") == "pipe":
        from afm.pipe.data import validate_checkpoint_normalization
        validate_checkpoint_normalization(payload, requested_config)
        return
    if payload.get("config", {}).get("task") == "airfoil":
        from afm.airfoil.data import validate_checkpoint_normalization
        validate_checkpoint_normalization(payload, requested_config)
        return
    from afm.data.normalization import normalization_from_state

    state = payload.get("normalization")
    config = payload.get("config", {})
    data = config.get("data", {})
    recorded_enabled = boolean(data.get("normalization", True), "checkpoint.data.normalization")
    if requested_config is not None:
        if config.get("task") != requested_config.get("task"):
            raise ValueError("checkpoint task does not match the requested config")
        requested_data = requested_config.get("data", {})
        if "normalization" in requested_data and boolean(requested_data["normalization"], "data.normalization") != recorded_enabled:
            raise ValueError("checkpoint normalization setting does not match the requested config")
    if state is None:
        if "normalization" in data:
            raise ValueError("checkpoint is missing its normalization state")
        return  # Generic models used in isolated interface checks have no data.
    try:
        normalizer = normalization_from_state(state)
        if "normalization" in data and normalizer.enabled != recorded_enabled:
            raise ValueError("normalization flag differs from saved config")
        if normalizer.enabled:
            kind = "darcy_pointwise" if config.get("task") == "darcy" else "temporal_global"
            if normalizer.kind != kind:
                raise ValueError(f"expected {kind}, got {normalizer.kind}")
            shape = (1, *config["model"]["spatial_shape"]) if kind == "darcy_pointwise" else ()
            for side in ("input", "target"):
                if tuple(torch.as_tensor(state[side]["mean"]).shape) != shape:
                    raise ValueError(f"{side} statistics do not match the configured grid")
                if float(state[side]["eps"]) != 1e-5:
                    raise ValueError("expected reference std + 1e-5 denominator")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid checkpoint normalization: {exc}") from exc


def save_last(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    global_step: int,
    stage: dict[str, Any],
    config: dict[str, Any],
    normalization: dict[str, Any] | None,
    seed: int,
) -> None:
    validate_prenorm_compatibility(model, config)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "gate_semantics": _gate_semantics(model),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "stage": dict(stage),
        "config": config,
        "normalization": normalization,
        "seed": int(seed),
        "rng_state": random_state(device=next(model.parameters(), torch.empty(0)).device),
    }
    _validate_normalization(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        # Keep the previous checkpoint intact until the replacement is fully
        # serialized and flushed. The same directory keeps the rename atomic.
        with tempfile.NamedTemporaryFile(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False,
        ) as handle:
            temporary = Path(handle.name)
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        atomic_replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _check_payload(payload: Any, path: Path) -> None:
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError(f"invalid checkpoint payload: {path}")
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(
            f"unsupported AFM checkpoint format {payload.get('format')!r}; "
            f"expected {CHECKPOINT_FORMAT!r}. Checkpoints must contain the "
            "matching model and normalization metadata."
        )


def read_checkpoint(path: Path, *, device: torch.device | str = "cpu") -> dict[str, Any]:
    """Read metadata/weights without restoring model or random state."""
    payload = torch.load(path, map_location=device, weights_only=False)
    _check_payload(payload, path)
    return payload


def load_last(path: Path, *, model: torch.nn.Module, optimizer: torch.optim.Optimizer | None = None, scheduler: Any = None, device: torch.device | str = "cpu", config: dict[str, Any] | None = None, payload: dict[str, Any] | None = None, restore_rng: bool = True) -> dict[str, Any]:
    payload = read_checkpoint(path, device=device) if payload is None else payload
    _check_payload(payload, path)
    validate_prenorm_compatibility(model, payload.get("config", {}), config)
    recorded_semantics = payload.get("gate_semantics")
    expected_semantics = _gate_semantics(model)
    # CPU libraries may round linspace or trigonometric coordinates differently.
    # Verify the exact training buffer against its recorded hash, and permit only
    # roundoff in the reconstructed grid. Other architecture checks remain exact.
    grid = payload["model"].get("coordinate_grid")
    recorded_coordinates = (recorded_semantics or {}).get("", {}).get("coordinates")
    if not isinstance(recorded_coordinates, dict) or not isinstance(grid, torch.Tensor):
        raise ValueError("Checkpoint is missing its coordinate grid or fingerprint")
    saved_grid = grid.detach().cpu()
    if saved_grid.dtype != torch.float32 or saved_grid.shape != model.coordinate_grid.shape:
        raise ValueError("Checkpoint coordinate grid shape or dtype differs")
    fingerprint = hashlib.sha256(saved_grid.numpy().astype("<f4", copy=False).tobytes()).hexdigest()
    if fingerprint != recorded_coordinates.get("sha256"):
        raise ValueError("Checkpoint coordinate fingerprint differs from its saved bytes")
    torch.testing.assert_close(saved_grid, model.coordinate_grid.detach().cpu(), rtol=0, atol=1e-7)
    expected_semantics[""]["coordinates"]["sha256"] = fingerprint
    if not isinstance(recorded_semantics, dict) or recorded_semantics != expected_semantics:
        raise ValueError(
            "checkpoint model/gate semantics do not match "
            "(architecture, prenorm, kernel, inverse FFT, coordinates, initialization or gate relation). "
            "Use the original matching config and implementation; no automatic conversion is performed."
        )
    # All semantic checks precede mutation of model, optimizer, scheduler or RNG.
    _validate_normalization(payload, config)
    model.load_state_dict(payload["model"])
    model.coordinate_metadata["sha256"] = fingerprint
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if restore_rng and payload.get("rng_state") is not None:
        model_device = next(model.parameters(), torch.empty(0, device=device)).device
        restore_random_state(payload["rng_state"], device=model_device,
                             source_device=payload.get("config", {}).get("device"))
    return payload
