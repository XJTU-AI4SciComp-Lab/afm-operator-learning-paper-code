"""AFM K=1 objective with weighted pair chunks and one update per trajectory batch."""
from __future__ import annotations
from contextlib import contextmanager, nullcontext
import random
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def capture_rng(device=None):
    device = torch.device(device) if device is not None else (torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu"))
    kind, keys, position, cached, value = np.random.get_state()
    return {"python": random.getstate(), "numpy": (kind, keys.tolist(), position, cached, value), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "cuda_device": str(device) if device.type == "cuda" else None}


def restore_rng(state, device=None):
    random.setstate(state["python"])
    kind, keys, position, cached, value = state["numpy"]
    np.random.set_state((kind, np.array(keys, dtype=np.uint32), position, cached, value))
    torch.set_rng_state(state["torch"].cpu())
    device = torch.device(device) if device is not None else (torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu"))
    if state["cuda"] is not None and device.type == "cuda":
        # Map the source run's active stream to the currently selected GPU.
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


def has_batchnorm(model):
    return any(isinstance(layer, torch.nn.modules.batchnorm._BatchNorm) for layer in model.modules())


@contextmanager
def preserve_bn_buffers(model):
    # Recomputed training-mode BN still uses batch statistics. Restore its running buffers
    # after recomputation so each training batch updates them exactly once.
    saved = [(module, {name: value.detach().clone() for name, value in module.named_buffers(recurse=False)
                        if name in {"running_mean", "running_var", "num_batches_tracked"}})
             for module in model.modules() if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)]
    try:
        yield
    finally:
        with torch.no_grad():
            for module, buffers in saved:
                for name, value in buffers.items():
                    getattr(module, name).copy_(value)


def predict_with_recompute(model, value, enabled):
    if not enabled:
        return model(value)
    native = getattr(model, "forward_checkpointed", None)
    if callable(native) and not has_batchnorm(model):
        return native(value)
    return checkpoint(model, value, use_reentrant=False, preserve_rng_state=True,
                      context_fn=lambda: (nullcontext(), preserve_bn_buffers(model)))


def physical_relative_l2(prediction, target, normalization):
    p, t = normalization.decode(prediction), normalization.decode(target)
    numerator = (p - t).flatten(1).norm(dim=1)
    denominator = t.flatten(1).norm(dim=1).clamp_min(1e-12)
    return (numerator / denominator).mean()


def backward_batch(model, physical_trajectory, normalization, *, pair_chunk_size=1280, recompute=True):
    if physical_trajectory.ndim != 4 or physical_trajectory.shape[-1] != 1:
        raise ValueError("Expected physical trajectories [B,T,N,1]")
    batch, frames, points, _ = physical_trajectory.shape
    if frames < 2:
        raise ValueError("At least two frames required")
    pairs = batch * (frames - 1)
    if has_batchnorm(model) and pair_chunk_size < pairs:
        raise ValueError("BatchNorm model cannot use ordinary state-pair microbatch accumulation")
    encoded = normalization.encode(physical_trajectory)
    inputs = encoded[:, :-1].reshape(pairs, points, 1)
    targets = encoded[:, 1:].reshape(pairs, points, 1)
    result = 0.0
    for first in range(0, pairs, pair_chunk_size):
        stop = min(pairs, first + pair_chunk_size)
        predicted = predict_with_recompute(model, inputs[first:stop], recompute)
        if predicted.shape != targets[first:stop].shape:
            raise ValueError(f"Wrong output shape: {tuple(predicted.shape)}")
        loss = physical_relative_l2(predicted, targets[first:stop], normalization) * ((stop - first) / pairs)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss; no optimizer update was performed")
        loss.backward()
        result += float(loss.detach())
    return result


def build_optimizer(model, training, updates_per_epoch):
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"])
    cfg = training["scheduler"]
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=training["learning_rate"],
        total_steps=training["epochs"] * updates_per_epoch, pct_start=cfg["pct_start"],
        div_factor=cfg["div_factor"], final_div_factor=cfg["final_div_factor"], cycle_momentum=cfg["cycle_momentum"])
    return optimizer, scheduler


def update_batch(model, trajectory, normalization, optimizer, scheduler, execution):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    try:
        value = backward_batch(model, trajectory, normalization,
                               pair_chunk_size=execution["pair_chunk_size"],
                               recompute=execution["activation_checkpointing"])
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
    except BaseException:
        optimizer.zero_grad(set_to_none=True)
        raise
    return value, float(norm)


def parameter_count(model):
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters() if p.requires_grad)
