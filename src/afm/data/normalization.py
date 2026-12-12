"""Task-specific, train-only normalization and differentiable physical decoding.

Darcy keeps independent input/target statistics at each spatial grid point.
Temporal tasks use one scalar mean and standard deviation.
Statistics are stored on CPU so checkpoint normalization is device independent.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
from afm.config import boolean


NORMALIZATION_VERSION = "ahpm-normalization-v1"
NORMALIZATION_EPS = 1.0e-5


def _portable_stat(value: Any) -> float | torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    return float(value)


def _copy_stats(stats: Mapping[str, Any]) -> dict[str, Any]:
    mean, std = _portable_stat(stats["mean"]), _portable_stat(stats["std"])
    eps = float(stats["eps"])
    if not math.isfinite(eps) or eps < 0:
        raise ValueError("normalization epsilon must be finite and non-negative")
    for name, value in (("mean", mean), ("std", std)):
        tensor = torch.as_tensor(value)
        if not torch.isfinite(tensor).all() or (name == "std" and (tensor < 0).any()):
            raise ValueError(f"invalid normalization {name}")
    if torch.as_tensor(mean).shape != torch.as_tensor(std).shape:
        raise ValueError("normalization mean/std shapes differ")
    if (torch.as_tensor(std) + eps <= 0).any():
        raise ValueError("normalization denominator must be positive")
    return {"mean": mean, "std": std, "eps": eps}


def _transform(value: torch.Tensor, state: Mapping[str, Any] | None, *, side: str, decode: bool) -> torch.Tensor:
    if side not in {"input", "target"}:
        raise ValueError(f"unknown normalization side: {side!r}")
    if state is None:
        return value
    if state.get("version") != NORMALIZATION_VERSION:
        raise ValueError("unsupported normalization state; use a checkpoint from the corrected training protocol")
    if not bool(state["enabled"]):
        return value
    stats = state[side]
    mean = torch.as_tensor(stats["mean"], device=value.device, dtype=value.dtype)
    std = torch.as_tensor(stats["std"], device=value.device, dtype=value.dtype)
    scale = std + float(stats["eps"])
    return value * scale + mean if decode else (value - mean) / scale


def decode_tensor(value: torch.Tensor, state: Mapping[str, Any] | None, *, side: str = "target") -> torch.Tensor:
    """Decode to physical units without detaching the prediction graph.

    ``None`` means the input is already physical. Input fields must request
    ``side='input'`` because Darcy's coefficient and solution statistics differ.
    """

    return _transform(value, state, side=side, decode=True)


class FieldNormalizer:
    """Common interface with distinct input/target statistics when required."""

    def __init__(self, *, kind: str = "identity", enabled: bool = False, input_stats: Mapping[str, Any] | None = None, target_stats: Mapping[str, Any] | None = None) -> None:
        if kind not in {"identity", "darcy_pointwise", "temporal_global", "temporal_channelwise"}:
            raise ValueError(f"unknown normalization kind: {kind!r}")
        identity = {"mean": 0.0, "std": 1.0, "eps": 0.0}
        if enabled and (input_stats is None or target_stats is None):
            raise ValueError("enabled normalization requires input and target statistics")
        self.kind = kind
        self.enabled = boolean(enabled, "normalization.enabled")
        self._state = {
            "version": NORMALIZATION_VERSION,
            "kind": kind,
            "enabled": self.enabled,
            "input": _copy_stats(input_stats if input_stats is not None else identity),
            "target": _copy_stats(target_stats if target_stats is not None else identity),
        }

    def encode_input(self, value: torch.Tensor) -> torch.Tensor:
        return _transform(value, self._state, side="input", decode=False)

    def encode_target(self, value: torch.Tensor) -> torch.Tensor:
        return _transform(value, self._state, side="target", decode=False)

    def decode_input(self, value: torch.Tensor) -> torch.Tensor:
        return decode_tensor(value, self._state, side="input")

    def decode_target(self, value: torch.Tensor) -> torch.Tensor:
        return decode_tensor(value, self._state, side="target")

    def __call__(self, value: torch.Tensor) -> torch.Tensor:
        return self.encode_input(value)

    def inverse(self, value: torch.Tensor) -> torch.Tensor:
        return self.decode_target(value)

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": NORMALIZATION_VERSION,
            "kind": self.kind,
            "enabled": self.enabled,
            "input": _copy_stats(self._state["input"]),
            "target": _copy_stats(self._state["target"]),
        }


def normalization_from_state(state: Mapping[str, Any]) -> FieldNormalizer:
    """Restore the exact checkpoint statistics, without accessing train data."""

    if state.get("version") != NORMALIZATION_VERSION:
        raise ValueError("unsupported normalization state; old scalar Darcy statistics cannot be reused")
    return FieldNormalizer(kind=str(state["kind"]), enabled=boolean(state["enabled"], "normalization.enabled"), input_stats=state["input"], target_stats=state["target"])


def fit_darcy_normalization(x: torch.Tensor, y: torch.Tensor) -> FieldNormalizer:
    """Match the reference sample-axis float32, unbiased grid statistics."""

    if x.ndim != 3 or x.shape != y.shape or x.shape[0] < 2:
        raise ValueError("Darcy normalization requires matching [N,H,W] fields with N >= 2")
    def stats(value: torch.Tensor) -> dict[str, Any]:
        value = value.detach().to(torch.float32)
        return {"mean": value.mean(dim=0, keepdim=True), "std": value.std(dim=0, unbiased=True, keepdim=True), "eps": NORMALIZATION_EPS}
    return FieldNormalizer(kind="darcy_pointwise", enabled=True, input_stats=stats(x), target_stats=stats(y))


def fit_temporal_normalization(values: torch.Tensor) -> FieldNormalizer:
    """Reference global population statistics over training trajectories only."""

    if not values.numel():
        raise ValueError("normalization requires non-empty training data")
    values = values.detach().to(torch.float64)
    stats = {"mean": float(values.mean()), "std": float(values.std(unbiased=False)), "eps": NORMALIZATION_EPS}
    return FieldNormalizer(kind="temporal_global", enabled=True, input_stats=stats, target_stats=stats)


__all__ = ["FieldNormalizer", "decode_tensor", "normalization_from_state", "fit_darcy_normalization", "fit_temporal_normalization", "NORMALIZATION_VERSION"]
