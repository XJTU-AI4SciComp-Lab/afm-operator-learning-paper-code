"""Core optimization protocol used by the AFM tasks.

The functions in this module deliberately operate on a *complete sample
batch*.  A temporal sample has shape ``[B, T, ...]``; the rollout starts at
each valid time index and unfolds ``K`` model predictions without detaching
intermediate predictions.  One call to :func:`train_batch` produces one
optimizer and scheduler update.

Losses are computed in physical units.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.checkpoint import checkpoint

from afm.config import positive_int
from afm.data.normalization import decode_tensor


def relative_l2(prediction: torch.Tensor, target: torch.Tensor, eps: float = 1.0e-12) -> torch.Tensor:
    """Return the relative L2 error, reduced over the complete batch."""

    if prediction.shape != target.shape:
        raise ValueError(f"prediction/target shapes differ: {tuple(prediction.shape)} != {tuple(target.shape)}")
    difference = (prediction - target).reshape(prediction.shape[0], -1)
    reference = target.reshape(target.shape[0], -1)
    numerator = torch.linalg.vector_norm(difference, dim=1)
    denominator = torch.linalg.vector_norm(reference, dim=1).clamp_min(eps)
    return (numerator / denominator).mean()


def _model_input(state: torch.Tensor) -> torch.Tensor:
    """Add the scalar field channel expected by a 2-D operator."""

    if state.ndim == 3:  # [B, H, W]
        return state.unsqueeze(1)
    if state.ndim == 4:
        return state
    raise ValueError(f"expected [B,H,W] or [B,C,H,W], got {tuple(state.shape)}")


def _model_output(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Canonicalize a model output to the target's scalar-field shape."""

    if output.shape == target.shape:
        return output
    if output.ndim == target.ndim + 1 and output.shape[1] == 1 and output.shape[0] == target.shape[0]:
        squeezed = output[:, 0]
        if squeezed.shape == target.shape:
            return squeezed
    raise ValueError(f"model output shape {tuple(output.shape)} does not match target {tuple(target.shape)}")


def rollout_loss(
    model: torch.nn.Module,
    trajectory: torch.Tensor,
    k: int,
    *,
    normalization: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Compute mean relative L2 over all valid starts and K steps.

    ``trajectory`` is ``[B,T,H,W]`` for Burgers/NS.  For static Darcy the
    caller uses :func:`field_loss`. Only the loss operands are decoded;
    normalized predictions remain in the graph as subsequent model inputs.
    ``normalization=None`` skips decoding and uses the supplied tensor space.
    """

    if trajectory.ndim not in (4, 5):
        raise ValueError(f"temporal trajectory must be [B,T,H,W] or [B,T,C,H,W], got {tuple(trajectory.shape)}")
    k = positive_int(k, "K")
    batch, frames = int(trajectory.shape[0]), int(trajectory.shape[1])
    if batch < 1 or k > frames - 1:
        raise ValueError(f"K={k} is invalid for a trajectory with {frames} frames")
    losses: list[torch.Tensor] = []
    for start in range(frames - k):
        state = trajectory[:, start]
        for step in range(k):
            prediction = model(_model_input(state))
            target = trajectory[:, start + step + 1]
            prediction = _model_output(prediction, target)
            losses.append(relative_l2(
                decode_tensor(prediction, normalization, side="target"),
                decode_tensor(target, normalization, side="target"),
            ))
            state = prediction
    return torch.stack(losses).mean()


def rollout_backward(
    model: torch.nn.Module,
    trajectory: torch.Tensor,
    k: int,
    *,
    normalization: dict[str, Any] | None = None,
    window_chunk_size: int = 8,
) -> torch.Tensor:
    """Accumulate the full temporal objective with a bounded window graph.

    Flatten the independent (sample, start) windows, process at most
    ``window_chunk_size`` together, and backpropagate each weighted chunk
    immediately. Every window retains its complete K-step feedback graph.
    Unequal final chunks are weighted by their window count, so the resulting
    parameter/input gradients equal :func:`rollout_loss` up to rounding.

    This function does not clear gradients or update an optimizer/scheduler.
    It returns a detached scalar for reporting. A caller must discard partial
    accumulated gradients if an exception occurs before all chunks finish.
    """

    if trajectory.ndim not in (4, 5):
        raise ValueError(f"temporal trajectory must be [B,T,H,W] or [B,T,C,H,W], got {tuple(trajectory.shape)}")
    k = positive_int(k, "K")
    chunk_size = positive_int(window_chunk_size, "window_chunk_size")
    batch, frames = int(trajectory.shape[0]), int(trajectory.shape[1])
    if batch < 1 or k > frames - 1:
        raise ValueError(f"K={k} is invalid for {batch} trajectories with {frames} frames")
    starts = frames - k
    total_windows = batch * starts
    total_loss = trajectory.new_zeros(())
    checkpointed_forward = getattr(model, "forward_checkpointed", None)
    for first in range(0, total_windows, chunk_size):
        stop = min(first + chunk_size, total_windows)
        flat_indices = torch.arange(first, stop, device=trajectory.device)
        sample_indices = torch.div(flat_indices, starts, rounding_mode="floor")
        start_indices = flat_indices.remainder(starts)
        # Index inside each chunk so its graph is independent of other chunks;
        # do not retain a common graph-bearing all-window view across backward.
        state = trajectory[sample_indices, start_indices]
        chunk_total = trajectory.new_zeros(())
        for step in range(k):
            inputs = _model_input(state)
            prediction = checkpointed_forward(inputs) if callable(checkpointed_forward) else checkpoint(model, inputs, use_reentrant=False)
            target = trajectory[sample_indices, start_indices + step + 1]
            prediction = _model_output(prediction, target)
            term = relative_l2(
                decode_tensor(prediction, normalization, side="target"),
                decode_tensor(target, normalization, side="target"),
            )
            chunk_total = chunk_total + term
            state = prediction
        weighted_loss = chunk_total * ((stop - first) / (total_windows * k))
        if not bool(torch.isfinite(weighted_loss)):
            raise FloatingPointError(f"non-finite rollout loss in windows [{first}, {stop})")
        weighted_loss.backward()
        total_loss.add_(weighted_loss.detach())
        # No graph-carrying output survives to the next independent chunk.
        del state, inputs, prediction, target, term, chunk_total, weighted_loss
        del flat_indices, sample_indices, start_indices
    return total_loss


def field_loss(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    normalization: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Compute physical relative L2 using the target field's normalizer.

    ``normalization=None`` means the supplied fields are already physical.
    """

    prediction = model(_model_input(inputs))
    prediction = _model_output(prediction, targets)
    return relative_l2(
        decode_tensor(prediction, normalization, side="target"),
        decode_tensor(targets, normalization, side="target"),
    )


def train_batch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    batch: Any,
    *,
    task: str,
    k: int,
    grad_clip: float,
    device: torch.device,
    normalization: dict[str, Any] | None = None,
    window_chunk_size: int = 8,
) -> float:
    """Perform exactly one optimizer/scheduler update for one full batch."""

    model.train()
    optimizer.zero_grad(set_to_none=True)
    if task == "darcy":
        if isinstance(batch, dict):
            inputs, targets = batch["input"], batch["target"]
        else:
            inputs, targets = batch
        inputs, targets = inputs.to(device), targets.to(device)
        loss = field_loss(model, inputs, targets, normalization=normalization)
    else:
        if isinstance(batch, dict):
            trajectory = batch.get("trajectory", batch.get("input"))
            if trajectory is None:
                raise KeyError("temporal batch must contain 'trajectory' or 'input'")
            trajectory = trajectory.to(device)
        else:
            trajectory = batch.to(device) if torch.is_tensor(batch) else batch[0].to(device)
        try:
            loss = rollout_backward(model, trajectory, k, normalization=normalization, window_chunk_size=window_chunk_size)
        except Exception:
            # A failed later chunk must not leave apparently usable partial
            # gradients for a caller that catches the error and retries.
            model.zero_grad(set_to_none=True)
            raise
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite loss: {loss.detach().cpu().item()}")
    if task == "darcy":
        loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip), error_if_nonfinite=True)
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    return float(loss.detach().cpu())
