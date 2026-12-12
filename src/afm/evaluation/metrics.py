"""Metrics and rollout helpers for completed AFM runs.

The public functions keep the reduction explicit: ``per_sample_relative_l2``
returns one value per leading batch item, while ``relative_l2`` returns their
mean.  This matches the training protocol and avoids mixing samples or rollout
steps when writing evaluation reports.
"""

from __future__ import annotations

from typing import Any

import torch


def per_sample_relative_l2(prediction: torch.Tensor, target: torch.Tensor, eps: float = 1.0e-12) -> torch.Tensor:
    """Return relative L2 for each leading batch item."""

    if prediction.shape != target.shape:
        raise ValueError(f"prediction/target shapes differ: {tuple(prediction.shape)} != {tuple(target.shape)}")
    if prediction.ndim == 0:
        raise ValueError("prediction and target must have a batch dimension")
    difference = (prediction - target).reshape(prediction.shape[0], -1)
    reference = target.reshape(target.shape[0], -1)
    numerator = torch.linalg.vector_norm(difference, dim=1)
    denominator = torch.linalg.vector_norm(reference, dim=1).clamp_min(float(eps))
    return numerator / denominator


def relative_l2(prediction: torch.Tensor, target: torch.Tensor, eps: float = 1.0e-12) -> torch.Tensor:
    """Return the batch mean of relative L2."""

    values = per_sample_relative_l2(prediction, target, eps=eps)
    return values.mean()


@torch.inference_mode()
def rollout_predictions(model: torch.nn.Module, trajectory: torch.Tensor, start: int, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Autoregressively predict ``steps`` frames from a complete trajectory.

    ``trajectory`` must be ``[B,T,...]`` and the model must map a frame to the
    next frame.  The returned tensors have shape ``[B,steps,...]``.  No model
    output is detached between steps beyond inference-mode semantics because
    this helper is for evaluation only.
    """

    if trajectory.ndim < 3:
        raise ValueError(f"trajectory must have [B,T,...] shape, got {tuple(trajectory.shape)}")
    if start < 0 or steps < 1 or start + steps >= trajectory.shape[1]:
        raise ValueError(f"rollout start={start}, steps={steps} exceeds {trajectory.shape[1]} frames")
    state = trajectory[:, start]
    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    for offset in range(int(steps)):
        model_input = state.unsqueeze(1) if state.ndim == 3 else state
        prediction = model(model_input)
        target = trajectory[:, start + offset + 1]
        if prediction.shape != target.shape:
            if prediction.ndim == target.ndim + 1 and prediction.shape[1] == 1 and prediction[:, 0].shape == target.shape:
                prediction = prediction[:, 0]
            else:
                raise ValueError(f"model output {tuple(prediction.shape)} does not match target {tuple(target.shape)}")
        predictions.append(prediction)
        targets.append(target)
        state = prediction
    return torch.stack(predictions, dim=1), torch.stack(targets, dim=1)


__all__ = ["per_sample_relative_l2", "relative_l2", "rollout_predictions"]
