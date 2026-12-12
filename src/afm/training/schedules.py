"""Optimizer and OneCycleLR construction."""

from __future__ import annotations

import math
from typing import Any

import torch

from afm.config import boolean


def updates_per_epoch(train_samples: int, batch_size: int, drop_last: bool = False) -> int:
    if train_samples <= 0 or batch_size <= 0:
        raise ValueError("train_samples and batch_size must be positive")
    return train_samples // batch_size if drop_last else math.ceil(train_samples / batch_size)


def build_optimizer_scheduler(model: torch.nn.Module, config: dict[str, Any], batches_per_epoch: int):
    training = config["training"]
    epochs = int(training["epochs"])
    scheduler_cfg = training.get("scheduler", {})
    cycle_momentum = boolean(scheduler_cfg.get("cycle_momentum", False), "training.scheduler.cycle_momentum")
    optimizer_name = str(training.get("optimizer", "AdamW"))
    if optimizer_name != "AdamW":
        raise ValueError(f"only AdamW is supported by the reproducibility protocol, got {optimizer_name}")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    if scheduler_cfg.get("type") != "OneCycleLR":
        raise ValueError("the reproducibility protocol requires OneCycleLR")
    total_steps = int(epochs * batches_per_epoch)
    if total_steps <= 0:
        raise ValueError("OneCycleLR requires at least one optimizer update")
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=float(training["learning_rate"]),
        total_steps=total_steps,
        pct_start=float(scheduler_cfg.get("pct_start", 0.3)),
        div_factor=float(scheduler_cfg.get("div_factor", 25.0)),
        final_div_factor=float(scheduler_cfg.get("final_div_factor", 10000.0)),
        cycle_momentum=cycle_momentum,
    )
    return optimizer, scheduler, {"updates_per_epoch": batches_per_epoch, "total_steps": total_steps}
