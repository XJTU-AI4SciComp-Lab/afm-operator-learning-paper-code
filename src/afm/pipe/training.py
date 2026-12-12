"""Independent static Pipe runner; no temporal stages or validation."""
from __future__ import annotations

import copy
import csv
import math
import platform
import sys
from pathlib import Path

import torch

from afm.data.loaders import close_dataloader
from afm.models.afm import build_model
from afm.training.checkpoint import read_checkpoint, seed_everything
from afm.training.protocol import field_loss
from afm.training.schedules import build_optimizer_scheduler
from afm.utils.runtime import configure_runtime
from .config import ROOT, load_config, run_directory
from .data import build_loader, collect_manifest
from .checkpoint import check_data_identity, restore, save


def train_batch(model, optimizer, scheduler, batch, *, device, normalization):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    try:
        loss = field_loss(model, batch["input"].to(device, non_blocking=True),
                          batch["target"].to(device, non_blocking=True), normalization=normalization)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite Pipe training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        return float(loss.detach().cpu())
    except BaseException:
        optimizer.zero_grad(set_to_none=True)
        raise


def _resume_rows(run_dir, checkpoint, epoch, step, updates, epochs):
    from afm.cli import train as shared
    if type(epoch) is not int or not 0 <= epoch <= epochs or type(step) is not int or step != epoch * updates:
        raise ValueError("Pipe checkpoint epoch/update count is inconsistent")
    path = run_dir / "history.csv"
    if not path.is_file():
        path = checkpoint.parent / "history.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != shared.HISTORY_COLUMNS:
            raise ValueError("invalid Pipe history columns")
        rows = list(reader)
    retained = []
    previous = None
    for index, row in enumerate(rows):
        if (set(row) != set(shared.HISTORY_COLUMNS) or None in row.values()):
            if index == len(rows) - 1 and retained and int(retained[-1]["epoch"]) == epoch:
                if str(row.get("epoch", "")).isdigit() and int(row["epoch"]) > epoch:
                    break
            raise ValueError("malformed Pipe history row")
        e = int(row["epoch"])
        if not 1 <= e <= epochs or (previous is not None and e != previous + 1):
            raise ValueError("Pipe history epochs are inconsistent")
        if int(row["K"]) != 1 or int(row["global_step"]) != e * updates:
            raise ValueError("Pipe history update counts are inconsistent")
        if not all(math.isfinite(float(row[key])) for key in ("loss", "learning_rate", "epoch_time_seconds")) or float(row["epoch_time_seconds"]) < 0:
            raise ValueError("invalid Pipe history values")
        if e <= epoch:
            retained.append(row)
        previous = e
    if rows and epoch and (not retained or int(retained[-1]["epoch"]) != epoch):
        raise ValueError("Pipe history is missing the checkpoint epoch")
    return retained


def run_seed(config, config_path, seed, *, resume=None):
    from afm.cli import train as shared
    config = copy.deepcopy(config)
    config["seeds"], config["seed"] = [seed], seed
    out = run_directory(config, seed)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        if resume is None or resume.resolve().parent != out:
            raise ValueError("Pipe output is non-empty; resume its own last.pt or choose a new run_name")
    payload = None if resume is None else read_checkpoint(resume)
    if payload is not None:
        if payload.get("seed") != seed:
            raise ValueError("Pipe resume seed does not match checkpoint")
        shared._validate_resume_training(config, payload.get("config"))
    runtime = configure_runtime(config)
    seed_everything(seed)
    device = shared._device(config)
    model = build_model(config, device=device, seed=seed)
    manifest = collect_manifest(config)
    if payload is not None:
        check_data_identity(payload, manifest)
        restore(resume, model=model, config=config, payload=payload, device=device, restore_rng=True)
    loader = build_loader(config, normalization=None if payload is None else payload["normalization"])
    try:
        normalization = loader.dataset.normalization_stats
        optimizer, scheduler, schedule = build_optimizer_scheduler(model, config, len(loader))
        rows, start, step = [], 1, 0
        if payload is not None:
            optimizer.load_state_dict(payload["optimizer"])
            scheduler.load_state_dict(payload["scheduler"])
            rows = _resume_rows(out, resume, payload["epoch"], payload["global_step"], len(loader), config["training"]["epochs"])
            if scheduler.last_epoch != payload["global_step"] or scheduler.total_steps != schedule["total_steps"]:
                raise ValueError("Pipe restored OneCycle schedule differs from checkpoint updates")
            start, step = payload["epoch"] + 1, payload["global_step"]
        out.mkdir(parents=True, exist_ok=True)
        if payload is not None:
            shared._write_history_atomic(out / "history.csv", rows)
            shared._copy_resume_checkpoint(resume, out / "last.pt")
        shared._write_json(out / "resolved_config.json", config)
        shared._write_json(out / "data_manifest.json", manifest)
        shared._write_json(out / "environment.json", {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "device": str(device), "seed": seed, "runtime": runtime, "schedule": schedule})
        for epoch in range(start, config["training"]["epochs"] + 1):
            began = shared._synchronized_time(device)
            total, count = 0.0, 0
            for batch in loader:
                loss = train_batch(model, optimizer, scheduler, batch, device=device, normalization=normalization)
                n = batch["input"].shape[0]
                total, count, step = total + loss * n, count + n, step + 1
            if count != config["data"]["train_samples"]:
                raise RuntimeError("Pipe epoch did not cover every training sample exactly once")
            row = {"epoch": epoch, "K": 1, "loss": total / count, "learning_rate": optimizer.param_groups[0]["lr"],
                   "global_step": step, "epoch_time_seconds": shared._synchronized_time(device) - began}
            rows.append(row)
            shared._write_history_atomic(out / "history.csv", rows)
            if epoch % config.get("checkpoint", {}).get("save_every_epochs", 1) == 0 or epoch == config["training"]["epochs"]:
                save(out / "last.pt", manifest=manifest, model=model, optimizer=optimizer, scheduler=scheduler,
                     epoch=epoch, global_step=step, stage={"epoch_start": 1, "epoch_end": config["training"]["epochs"], "K": 1},
                     config=config, normalization=normalization, seed=seed)
            print(f"[pipe seed={seed}] epoch={epoch} loss={row['loss']:.8g} time={row['epoch_time_seconds']:.3f}s", flush=True)
        summary = shared._timing_summary(rows, config["training"]["epochs"])
        shared._write_json(out / "training_summary.json", summary)
        print(f"[pipe seed={seed}] mean epoch time: {summary['mean_epoch_time_seconds']} s", flush=True)
        return out
    finally:
        close_dataloader(loader)


def run(config_path: Path, *, seeds=None, resume=None):
    from afm.cli.train import _seed_value
    config = load_config(config_path)
    selected = seeds if seeds is not None else config.get("seeds", [42])
    if not isinstance(selected, list) or not selected:
        raise ValueError("seeds must be a non-empty list")
    selected = [_seed_value(seed, "seed") for seed in selected]
    if len(set(selected)) != len(selected) or (resume is not None and len(selected) != 1):
        raise ValueError("seeds must be distinct; resume requires exactly one seed")
    for seed in selected:
        out = run_seed(config, config_path, seed, resume=resume)
        from afm.evaluation import evaluate_run
        evaluate_run(config_path, out)
    return 0
