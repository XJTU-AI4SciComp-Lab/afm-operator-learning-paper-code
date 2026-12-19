"""Formal AFM training entry point.

This command implements the frozen reproducibility protocol.  It intentionally
does not create a validation loader or select a best checkpoint: every run
ends with ``last.pt`` and an independent test evaluation.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import time
from numbers import Real
from pathlib import Path
from typing import Any, Callable

import torch

from afm.config import boolean, nonnegative_int, positive_int
from afm.config.evaluation import validate_evaluation_config
from afm.data.loaders import close_dataloader
from afm.data.provenance import collect_data_manifest
from afm.utils.io import atomic_replace
from afm.training.checkpoint import load_last, read_checkpoint, save_last, seed_everything
from afm.training.protocol import train_batch
from afm.training.schedules import build_optimizer_scheduler
from afm.utils.runtime import configure_runtime


ROOT = Path(__file__).resolve().parents[3]
HISTORY_BASE_COLUMNS = ["epoch", "K", "loss", "learning_rate", "global_step"]
HISTORY_COLUMNS = [*HISTORY_BASE_COLUMNS, "epoch_time_seconds"]


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("config root must be a mapping")
    return config


def _device(config: dict[str, Any]) -> torch.device:
    requested = str(config.get("device", "auto"))
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    result = torch.device(requested)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"requested {result}, but CUDA is unavailable")
    return result


def _parse_stage(stage: Any, index: int) -> dict[str, int]:
    name = f"time.stages[{index}]"
    if not isinstance(stage, dict):
        raise ValueError(f"{name} must be a mapping")
    return {key: positive_int(stage.get(key), f"{name}.{key}") for key in ("epoch_start", "epoch_end", "K")}


def _stage_for_epoch(config: dict[str, Any], epoch: int) -> dict[str, int]:
    stages = config.get("time", {}).get("stages", [])
    if config["task"] == "darcy":
        return {"epoch_start": 1, "epoch_end": positive_int(config["training"].get("epochs"), "training.epochs"), "K": 1}
    for index, stage in enumerate(stages):
        parsed = _parse_stage(stage, index)
        if parsed["epoch_start"] <= epoch <= parsed["epoch_end"]:
            return parsed
    raise ValueError(f"epoch {epoch} is not covered by config.time.stages")


def _validate_stages(config: dict[str, Any]) -> None:
    epochs = positive_int(config["training"].get("epochs"), "training.epochs")
    if config["task"] == "darcy":
        return
    positive_int(config["training"].get("window_chunk_size", 8), "training.window_chunk_size")
    expected = 1
    frames = positive_int(config["data"].get("frames"), "data.frames")
    stages = config.get("time", {}).get("stages")
    if not isinstance(stages, list) or not stages:
        raise ValueError("temporal tasks require a non-empty time.stages list")
    for index, stage in enumerate(stages):
        parsed = _parse_stage(stage, index)
        start, end, k = parsed["epoch_start"], parsed["epoch_end"], parsed["K"]
        if start != expected or end < start or end > epochs:
            raise ValueError(f"stages must be contiguous inclusive ranges, got {stage}")
        if not 1 <= k <= frames - 1:
            raise ValueError(f"K={k} is invalid for {frames} frames")
        expected = end + 1
    if expected != epochs + 1:
        raise ValueError(f"stages stop at epoch {expected - 1}, expected {epochs}")


def _validate_fixed_protocol(config: dict[str, Any]) -> None:
    """Validate the objective, optimizer and checkpoint protocol."""
    boolean(config.get("model", {}).get("prenorm", False), "model.prenorm")
    training = config["training"]
    if training.get("loss", "relative_l2") != "relative_l2":
        raise ValueError("training.loss must be relative_l2")
    clipping = training.get("grad_clip")
    if isinstance(clipping, bool) or not isinstance(clipping, Real) or clipping != 1.0:
        raise ValueError("training.grad_clip must be 1")
    checkpoint = config.get("checkpoint", {})
    if checkpoint.get("filename", "last.pt") != "last.pt":
        raise ValueError("checkpoint.filename must be last.pt")
    positive_int(checkpoint.get("save_every_epochs", 1), "checkpoint.save_every_epochs")


def _seed_value(value: Any, name: str) -> int:
    seed = nonnegative_int(value, name)
    # NumPy's public seeding API, used alongside Python and Torch, is uint32.
    if seed > 2**32 - 1:
        raise ValueError(f"{name} must be at most 2**32 - 1")
    return seed


def _selected_seeds(config: dict[str, Any], seeds: list[int] | None) -> list[int]:
    requested = seeds if seeds is not None else config.get("seeds", [42])
    if not isinstance(requested, list) or not requested:
        raise ValueError("seeds must be a non-empty list")
    selected = [_seed_value(value, f"seeds[{index}]") for index, value in enumerate(requested)]
    if len(set(selected)) != len(selected):
        raise ValueError("seeds must not contain duplicates")
    return selected


def _load_data(config: dict[str, Any], *, normalization: dict[str, Any] | None = None, include_test: bool = True):
    """Build training data, optionally including a separate test loader.

    Formal training can omit test data until the independent evaluation phase.
    The default retains the existing train/test/statistics return contract.
    """

    from afm.data.loaders import build_dataloader

    train_loader = build_dataloader(config, split="train", shuffle=True, normalization=normalization)
    try:
        stats = getattr(train_loader.dataset, "normalization_stats", None)
        if stats is None:
            normalizer = getattr(train_loader.dataset, "normalizer", None)
            state_dict = getattr(normalizer, "state_dict", None)
            if callable(state_dict):
                stats = state_dict()
        test_loader = build_dataloader(config, split="test", shuffle=False, normalization=stats) if include_test else None
        return train_loader, test_loader, stats
    except BaseException:
        close_dataloader(train_loader)
        raise


def _build_model(config: dict[str, Any], device: torch.device, *, seed: int | None = None) -> torch.nn.Module:
    from afm.models.afm import build_model

    return build_model(config, device=device, seed=seed)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def _validate_resume_training(config: dict[str, Any], recorded: dict[str, Any]) -> None:
    """Reject changes to the saved optimization/data protocol before restore.

    Chunk size and worker settings affect execution only. Batch size affects
    gradient updates and the OneCycle schedule, so it cannot change on resume.
    Evaluation loads weights separately and does not use this resume check.
    """
    def signature(source: dict[str, Any]) -> dict[str, Any]:
        training = source.get("training", {})
        data = dict(source.get("data", {}))
        return {
            "task": source.get("task"),
            "prenorm": boolean(source.get("model", {}).get("prenorm", False), "model.prenorm"),
            "training": {
                **{key: training.get(key) for key in (
                    "epochs", "batch_size", "learning_rate", "weight_decay", "grad_clip",
                )},
                "optimizer": training.get("optimizer", "AdamW"),
                "loss": training.get("loss", "relative_l2"),
                "drop_last": training.get("drop_last", False),
                "scheduler": training.get("scheduler", {}),
            },
            "data": data,
            "stages": source.get("time", {}).get("stages", []),
            "precision": source.get("precision", "fp32"),
            "amp": source.get("amp", False),
            "tf32": source.get("tf32", False),
        }

    if not isinstance(recorded, dict) or signature(config) != signature(recorded):
        raise ValueError(
            "resume training protocol does not match the checkpoint "
            "(model.prenorm, batch size, epochs, optimizer/scheduler, data or K stages). "
            "Use the original config to resume, or start a fresh run for a changed protocol."
        )


def _run_directory(config: dict[str, Any], seed: int) -> Path:
    output_root = Path(str(config.get("output_root", "outputs")))
    if output_root.is_absolute():
        raise ValueError("output_root must be relative to repository root")
    run_dir = (ROOT / output_root / str(config["task"]) / str(config["run_name"]) / f"seed_{seed}").resolve()
    run_dir.relative_to(ROOT.resolve())
    return run_dir


def _batch_samples(batch: Any, task: str) -> int:
    if isinstance(batch, dict):
        value = batch.get("input") if task == "darcy" else batch.get("trajectory", batch.get("input"))
    elif isinstance(batch, (tuple, list)):
        value = batch[0] if batch else None
    else:
        value = batch
    if not torch.is_tensor(value) or value.ndim < 1 or value.shape[0] < 1:
        raise ValueError("training batch must contain a non-empty sample tensor")
    return int(value.shape[0])


def _synchronized_time(device: torch.device) -> float:
    """Read a monotonic wall clock after work on the selected CUDA device finishes."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _timing_summary(rows: list[dict[str, Any]], completed_epochs: int) -> dict[str, Any]:
    """Summarize measured epochs only; absent historical timings are unknown."""
    durations = [float(row["epoch_time_seconds"]) for row in rows if row.get("epoch_time_seconds", "") != ""]
    total = math.fsum(durations)
    return {
        "completed_epochs": completed_epochs,
        "timed_epochs": len(durations),
        "timing_complete": len(durations) == completed_epochs,
        "total_epoch_time_seconds": total,
        "mean_epoch_time_seconds": total / len(durations) if durations else None,
        "timing_scope": "data iteration, transfers, forward, backward, optimizer and scheduler; CUDA synchronized",
        "excluded_from_epoch_time": ["initial setup", "history/checkpoint writing", "final evaluation", "interruption downtime"],
    }


def _resume_history(config: dict[str, Any], run_dir: Path, checkpoint: Path,
                    epoch: int, global_step: int, updates_per_epoch: int) -> list[dict[str, Any]]:
    """Validate complete history before retaining the checkpoint's prefix."""
    if type(epoch) is not int or not 0 <= epoch <= config["training"]["epochs"]:
        raise ValueError("resume checkpoint epoch is outside the configured training range")
    if type(global_step) is not int or global_step != epoch * updates_per_epoch:
        raise ValueError("resume checkpoint global_step does not match its epoch and batch count")
    path = run_dir / "history.csv"
    if not path.exists():
        path = checkpoint.parent / "history.csv"
    if not path.exists():
        return []  # A standalone copied checkpoint need not include old logs.
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        if columns not in (HISTORY_BASE_COLUMNS, HISTORY_COLUMNS):
            raise ValueError(f"invalid resume history columns: {path}")
        rows = list(reader)
    previous = None
    retained = []
    for index, row in enumerate(rows):
        # Old append-based histories can end in a torn, uncommitted CSV row.
        # Recover only when the checkpoint's complete prefix is already intact
        # and the partial row identifies a later epoch. Committed corruption,
        # duplicate epochs and malformed interior rows must still fail.
        malformed = set(row) != set(columns) or any(value is None for value in row.values())
        if malformed and index == len(rows) - 1 and retained and int(retained[-1]["epoch"]) == epoch:
            try:
                future_epoch = int(row.get("epoch", ""))
            except (TypeError, ValueError):
                future_epoch = -1
            if future_epoch > epoch:
                break
        try:
            if malformed:
                raise ValueError("malformed row")
            if columns == HISTORY_BASE_COLUMNS:
                row["epoch_time_seconds"] = ""  # Past timings cannot be reconstructed.
            row_epoch, row_k, row_step = (int(row[key]) for key in ("epoch", "K", "global_step"))
            if not 1 <= row_epoch <= config["training"]["epochs"]:
                raise ValueError("epoch outside configured range")
            if previous is not None and row_epoch != previous + 1:
                raise ValueError("epochs are duplicated, unordered or missing")
            if row_step != row_epoch * updates_per_epoch:
                raise ValueError("global_step differs from epoch and batch count")
            if row_k != _stage_for_epoch(config, row_epoch)["K"]:
                raise ValueError("K differs from configured stage")
            if not all(math.isfinite(float(row[key])) for key in ("loss", "learning_rate")):
                raise ValueError("non-finite loss or learning rate")
            if row["epoch_time_seconds"] != "":
                duration = float(row["epoch_time_seconds"])
                if not math.isfinite(duration) or duration < 0:
                    raise ValueError("epoch_time_seconds must be finite and nonnegative, or blank if unknown")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid resume history {path}: {exc}") from exc
        previous = row_epoch
        if row_epoch <= epoch:
            retained.append(row)
    if rows and epoch > 0 and (not retained or int(retained[-1]["epoch"]) != epoch):
        raise ValueError(f"resume history does not contain checkpoint epoch {epoch}: {path}")
    return retained


def _write_history_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=HISTORY_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        atomic_replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _copy_resume_checkpoint(source: Path, destination: Path) -> None:
    if source.resolve() == destination.resolve():
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".resume.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
        shutil.copyfile(source, temporary)
        atomic_replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _run_seed(config: dict[str, Any], config_path: Path, seed: int, resume: Path | None = None,
              *, model_factory: Callable[..., torch.nn.Module] | None = None) -> Path:
    seed = _seed_value(seed, "seed")
    run_dir = _run_directory(config, seed)
    if run_dir.exists() and not run_dir.is_dir():
        raise ValueError(f"run output path already exists as a file: {run_dir}")
    if run_dir.exists() and any(run_dir.iterdir()):
        if resume is None:
            raise ValueError(f"run output directory is already non-empty: {run_dir}; use --resume or a new run_name")
        if resume.resolve().parent != run_dir:
            raise ValueError(
                f"external checkpoint cannot resume into non-empty run directory: {run_dir}; "
                "resume from a checkpoint in that directory or use a new empty run directory"
            )
    recorded = None
    if resume is not None:
        # Validate identity before load_last can restore model/optimizer/RNG.
        # Reading on CPU also avoids a duplicate checkpoint allocation on GPU.
        recorded = read_checkpoint(resume, device="cpu")
        try:
            recorded_seed = _seed_value(recorded["seed"], "checkpoint.seed")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("resume checkpoint must record its actual seed") from exc
        if recorded_seed != seed:
            raise ValueError(f"resume checkpoint seed {recorded_seed} does not match requested seed {seed}")
        _validate_resume_training(config, recorded.get("config"))
    # Keep the caller's multi-seed config untouched while every run's saved
    # config and checkpoint describe precisely the seed that created it.
    config = copy.deepcopy(config)
    config["seeds"] = [seed]
    config["seed"] = seed
    runtime = configure_runtime(config)
    seed_everything(seed)
    device = _device(config)
    model = (model_factory or _build_model)(config, device, seed=seed)
    model.to(device)
    # Restore the exact fitted train statistics before encoding any data.
    # Constructing loaders/optimizers below does not consume the shuffle RNG.
    payload = None if resume is None else load_last(resume, model=model, device=device, config=config, payload=recorded)
    train_loader, _, normalization = _load_data(config, normalization=None if payload is None else payload["normalization"], include_test=False)
    try:
        optimizer, scheduler, schedule_info = build_optimizer_scheduler(model, config, len(train_loader))
        if payload is not None:
            optimizer.load_state_dict(payload["optimizer"])
            if scheduler is not None and payload.get("scheduler") is not None:
                scheduler.load_state_dict(payload["scheduler"])

        # Reject incompatible checkpoints before changing saved run evidence.
        start_epoch, global_step = 1, 0
        history_rows = None
        if payload is not None:
            checkpoint_epoch = payload["epoch"]
            global_step = payload.get("global_step", 0)
            history_rows = _resume_history(config, run_dir, resume, checkpoint_epoch, global_step, len(train_loader))
            start_epoch = checkpoint_epoch + 1

        data_manifest = collect_data_manifest(config, repo_root=ROOT)
        run_dir.mkdir(parents=True, exist_ok=True)
        if history_rows is not None:
            _write_history_atomic(run_dir / "history.csv", history_rows)
            _copy_resume_checkpoint(resume, run_dir / str(config.get("checkpoint", {}).get("filename", "last.pt")))
        _write_json(run_dir / "resolved_config.json", config)
        _write_json(run_dir / "data_manifest.json", data_manifest)
        _write_json(run_dir / "environment.json", {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "device": str(device), "seed": seed, "schedule": schedule_info, "runtime": runtime})

        history_path = run_dir / "history.csv"
        timed_history = [] if history_rows is None else list(history_rows)
        for epoch in range(start_epoch, int(config["training"]["epochs"]) + 1):
            epoch_started = _synchronized_time(device)
            stage = _stage_for_epoch(config, epoch)
            weighted_loss, sample_count = 0.0, 0
            for batch in train_loader:
                batch_samples = _batch_samples(batch, str(config["task"]))
                loss = train_batch(
                    model, optimizer, scheduler, batch,
                    task=str(config["task"]), k=int(stage["K"]),
                    grad_clip=float(config["training"]["grad_clip"]),
                    device=device, normalization=normalization,
                    window_chunk_size=config["training"].get("window_chunk_size", 8),
                )
                weighted_loss += loss * batch_samples
                sample_count += batch_samples
                global_step += 1
            if not sample_count:
                raise RuntimeError("training loader produced no batches")
            mean_loss = weighted_loss / sample_count
            lr = float(optimizer.param_groups[0]["lr"])
            epoch_seconds = _synchronized_time(device) - epoch_started
            row = {"epoch": epoch, "K": stage["K"], "loss": mean_loss, "learning_rate": lr, "global_step": global_step, "epoch_time_seconds": epoch_seconds}
            timed_history.append(row)
            _write_history_atomic(history_path, timed_history)
            save_every = int(config.get("checkpoint", {}).get("save_every_epochs", 1))
            if epoch % save_every == 0 or epoch == int(config["training"]["epochs"]):
                save_last(run_dir / str(config.get("checkpoint", {}).get("filename", "last.pt")), model=model, optimizer=optimizer, scheduler=scheduler, epoch=epoch, global_step=global_step, stage=stage, config=config, normalization=normalization, seed=seed)
            print(f"[{config['task']} seed={seed}] epoch={epoch} loss={mean_loss:.8g} time={epoch_seconds:.3f}s", flush=True)
        summary = _timing_summary(timed_history, int(config["training"]["epochs"]))
        _write_json(run_dir / "training_summary.json", summary)
        average = summary["mean_epoch_time_seconds"]
        mean_text = "unavailable" if average is None else f"{average:.3f} s"
        print(f"[{config['task']} seed={seed}] mean epoch time: {mean_text} ({summary['timed_epochs']}/{summary['completed_epochs']} epochs timed)")
        return run_dir
    finally:
        close_dataloader(train_loader)


def run(config_path: Path, *, seeds: list[int] | None = None, resume: Path | None = None,
        model_factory: Callable[..., torch.nn.Module] | None = None,
        evaluation_runner: Callable[..., Any] | None = None,
        config_override: dict[str, Any] | None = None, evaluate_after: bool = True) -> int:
    config = copy.deepcopy(config_override) if config_override is not None else _load_yaml(config_path)
    if config.get("task") == "pipe":
        from afm.pipe.training import run as run_pipe
        return run_pipe(config_path, seeds=seeds, resume=resume)
    if config.get("task") == "airfoil":
        from afm.airfoil.training import run as run_airfoil
        return run_airfoil(config_path, seeds=seeds, resume=resume)
    if config.get("task") not in {"darcy", "burgers"}:
        raise ValueError("unsupported training task")
    if "validation" in config or "validation_count" in config:
        raise ValueError("validation fields are forbidden by the protocol")
    _validate_stages(config)
    configure_runtime(config)
    _validate_fixed_protocol(config)
    validate_evaluation_config(config)
    for seed in _selected_seeds(config, seeds):
        if model_factory is None:
            run_dir = _run_seed(config, config_path, seed, resume=resume)
        else:
            run_dir = _run_seed(config, config_path, seed, resume=resume, model_factory=model_factory)
        # Evaluate the saved final weights, using their training statistics.
        from afm.evaluation import evaluate_run

        if evaluate_after:
            (evaluation_runner or evaluate_run)(config_path.resolve(), run_dir)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--seed", action="append", type=int, help="override config seeds; may be repeated")
    parser.add_argument("--resume", nargs="?", type=Path, const=True, metavar="CHECKPOINT",
                        help="Resume the selected runs or load an explicit checkpoint.")
    args = parser.parse_args(argv)
    path = args.config if args.config.is_absolute() else ROOT / args.config
    if args.resume is True:
        config = _load_yaml(path)
        for seed in _selected_seeds(config, args.seed):
            checkpoint = _run_directory(config, seed) / "last.pt"
            resume = checkpoint if args.seed is not None or checkpoint.is_file() else None
            run(path.resolve(), seeds=[seed], resume=resume)
        return 0
    resume = None if args.resume is None else ROOT / args.resume
    return run(path.resolve(), seeds=args.seed, resume=resume)


if __name__ == "__main__":
    raise SystemExit(main())
