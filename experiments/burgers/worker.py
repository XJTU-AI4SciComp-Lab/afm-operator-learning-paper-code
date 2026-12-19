"""One model per process. Checkpoints include the sampler and all RNG states."""
from __future__ import annotations
import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "burgers"


import torch
from torch.utils.data import DataLoader
from .data import Normalization, Trajectories, fit_normalization, inspect_data
from .evaluate import evaluate_model
from .models import build
from .protocol import (canonical_hash, compatible_sources, data_path, execution_for, identity,
                       inside_output, read_json, run_directory, sha256, source_manifest,
                       validate_config, write_json)
from .training import (build_optimizer, capture_rng, parameter_count, restore_rng,
                       seed_everything, update_batch)


def save_checkpoint(path, state):
    path = inside_output(path)
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def execute(config, model_name, *, resume=False, evaluate_only=False, _testing=False):
    if not _testing:
        validate_config(config)
    directory = run_directory(config, model_name)
    checkpoint_path = directory / "last.pt"
    if not resume and not evaluate_only and directory.exists() and any(directory.iterdir()):
        raise ValueError(f"Refusing to overwrite existing run {directory}")
    requested = config["execution"]["device"]
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; choose --device cpu explicitly")
    seed_everything(42)
    coordinates, times, dataset = inspect_data(config)
    if not _testing:
        from .data import verify_paper_data
        verify_paper_data(data_path(config), dataset["file_sha256"])
    current_sources = source_manifest()
    sources = current_sources
    saved = None
    if resume or evaluate_only:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not compatible_sources(saved.get("source_hashes"), current_sources):
            raise ValueError("Checkpoint identity differs: source code changed")
        # Keep the original run identity for its checkpoint, manifest and metrics.
        sources = saved["source_hashes"]
    signature = identity(config, model_name, dataset, sources)
    if saved is not None:
        if saved.get("signature") != signature or saved.get("model_name") != model_name:
            raise ValueError("Checkpoint identity differs: source, model, data or scientific protocol changed")
        normalization = Normalization.from_state(saved["normalization"])
    else:
        normalization = fit_normalization(data_path(config), config["data"]["train_samples"])
    execution = execution_for(config, model_name)
    # Continue an existing run with its recorded chunk unless the caller supplied --pair-chunk.
    if resume and isinstance(config["execution"]["pair_chunk_size"], dict):
        execution["pair_chunk_size"] = saved["config"]["execution"]["pair_chunk_size"]
    config = dict(config, models=[model_name], execution=execution)
    if not _testing:
        validate_config(config)
    model = build(model_name, coordinates).to(device)
    if saved:
        model.load_state_dict(saved["model_state"], strict=True)
    train_samples = config["data"]["train_samples"]
    test_samples = config["data"]["test_samples"]
    train_data = Trajectories(data_path(config), 0, train_samples)
    test_data = Trajectories(data_path(config), train_samples, train_samples + test_samples)
    sampler = torch.Generator().manual_seed(42)
    training = config["training"]
    batches = math.ceil(train_samples / training["batch_size"])
    train_loader = DataLoader(train_data, batch_size=training["batch_size"], shuffle=True, generator=sampler,
                              drop_last=False, num_workers=execution["num_workers"], pin_memory=device.type == "cuda")
    test_loader = DataLoader(test_data, batch_size=config["evaluation"]["batch_size"], shuffle=False,
                             num_workers=0, pin_memory=device.type == "cuda")
    optimizer, scheduler = build_optimizer(model, training, batches)
    epoch = 0
    global_step = 0
    elapsed = 0.0
    training_peak = None
    execution_history = []
    if saved:
        epoch = int(saved["epoch"])
        global_step = int(saved["global_step"])
        elapsed = float(saved["training_seconds"])
        training_peak = saved.get("training_peak_allocated_bytes")
        execution_history = saved.get("execution_history", [])
        if global_step != epoch * batches or not 0 <= epoch <= training["epochs"]:
            raise ValueError("Inconsistent checkpoint epoch/update counters")
        if not evaluate_only:
            optimizer.load_state_dict(saved["optimizer_state"])
            for state in optimizer.state.values():
                for key, value in state.items():
                    # Adam's scalar step stays on CPU unless capturable; moments follow parameters.
                    if isinstance(value, torch.Tensor) and key != "step":
                        state[key] = value.to(device)
            scheduler.load_state_dict(saved["scheduler_state"])
            sampler.set_state(saved["sampler_state"].cpu())
            restore_rng(saved["rng_state"], device)
    if evaluate_only and epoch != training["epochs"]:
        raise ValueError("Formal evaluation requires the final epoch500 checkpoint")
    directory.mkdir(parents=True, exist_ok=True)
    invocation = {"mode": "evaluate" if evaluate_only else ("resume" if resume else "train"),
                  "execution": execution, "device": str(device), "epoch_loaded": epoch,
                  "source_manifest_sha256": canonical_hash(current_sources),
                  "python": sys.version, "torch": str(torch.__version__),
                  "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"}
    write_json(directory / "latest_invocation.json", invocation)
    if not (directory / "resolved_config.json").is_file():
        write_json(directory / "resolved_config.json", dict(config, selected_model=model_name))
    if not (directory / "manifest.json").is_file():
        write_json(directory / "manifest.json", {"signature": signature, "model": model_name,
        "dataset": dataset, "source_hashes": sources, "normalization": normalization.state_dict(),
        "coordinates": coordinates.tolist(), "time_values": times.tolist(),
        "trainable_real_parameters": parameter_count(model), "execution": execution,
        "python": sys.version, "torch": str(torch.__version__), "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"})
    if resume and epoch == training["epochs"]:
        old_metrics = read_json(directory / "evaluation/metrics.json")
        required = old_metrics.get("required_files", [])
        complete = (read_json(directory / "status.json").get("status") == "complete"
                    and old_metrics.get("signature") == signature
                    and old_metrics.get("checkpoint_sha256") == sha256(checkpoint_path)
                    and old_metrics.get("completed") is True and bool(required))
        for filename in required:
            artifact = (directory / "evaluation" / filename).resolve()
            try:
                artifact.relative_to((directory / "evaluation").resolve())
                complete = complete and artifact.is_file()
                if complete:
                    complete = old_metrics.get("artifact_sha256", {}).get(filename) == sha256(artifact)
            except ValueError:
                complete = False
        if complete:
            train_data.close()
            test_data.close()
            print(f"{model_name}: final checkpoint and evaluation already complete; skipped", flush=True)
            return old_metrics
    if not evaluate_only and epoch < training["epochs"]:
        execution_history = execution_history + [invocation]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        if not evaluate_only:
            # Epoch-end checkpoints are atomic. Remove log rows after the resumed checkpoint,
            # if a crash occurred between log output and the previous atomic checkpoint rename.
            log_path = directory / "training.csv"
            history = []
            if saved and log_path.is_file():
                with log_path.open(newline="", encoding="utf-8") as handle:
                    history = [row for row in csv.DictReader(handle) if int(row["epoch"]) <= epoch]
            fields = ["epoch", "global_step", "physical_relative_l2", "learning_rate", "epoch_seconds"]
            with log_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(history)
                handle.flush()
                for current in range(epoch + 1, training["epochs"] + 1):
                    write_json(directory / "status.json", {"status": "training", "epoch": current,
                        "completed_epochs": current - 1, "global_step": global_step, "signature": signature})
                    started = time.perf_counter()
                    total_loss = 0.0
                    seen = 0
                    for batch in train_loader:
                        trajectory = batch["trajectory"].to(device, non_blocking=device.type == "cuda")
                        loss, _ = update_batch(model, trajectory, normalization, optimizer, scheduler, execution)
                        total_loss += loss * trajectory.shape[0]
                        seen += trajectory.shape[0]
                        global_step += 1
                    if seen != train_samples:
                        raise RuntimeError("Training sample coverage mismatch")
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    seconds = time.perf_counter() - started
                    elapsed += seconds
                    epoch = current
                    if device.type == "cuda":
                        training_peak = max(training_peak or 0, torch.cuda.max_memory_allocated(device))
                    state = {"schema_version": 1, "signature": signature, "model_name": model_name,
                        "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(), "sampler_state": sampler.get_state(),
                        "rng_state": capture_rng(device), "epoch": epoch, "global_step": global_step,
                        "training_seconds": elapsed, "training_peak_allocated_bytes": training_peak,
                        "execution_history": execution_history,
                        "normalization": normalization.state_dict(),
                        "config": config, "dataset": dataset, "source_hashes": sources}
                    save_checkpoint(checkpoint_path, state)
                    writer.writerow({"epoch": epoch, "global_step": global_step,
                        "physical_relative_l2": total_loss / seen,
                        "learning_rate": optimizer.param_groups[0]["lr"], "epoch_seconds": seconds})
                    handle.flush()
                    print(f"{model_name} epoch {epoch}/{training['epochs']} loss={total_loss / seen:.8g} updates={global_step}", flush=True)
        if epoch != training["epochs"]:
            raise ValueError("Only a completed final checkpoint may enter the main comparison")
        write_json(directory / "training_summary.json", {"completed_epochs": epoch, "global_step": global_step,
            "training_seconds": elapsed, "trainable_real_parameters": parameter_count(model),
            "training_peak_allocated_bytes": training_peak,
            "signature": signature, "execution_history": execution_history})
        metadata = {"model": model_name, "seed": 42, "epoch": epoch, "signature": signature,
                    "checkpoint_sha256": sha256(checkpoint_path), "evaluation_execution": invocation}
        # Evaluation memory measurements must not include retained Adam moments or grads.
        model.zero_grad(set_to_none=True)
        optimizer = scheduler = saved = state = batch = trajectory = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        write_json(directory / "status.json", dict(metadata, status="evaluating"))
        metrics = evaluate_model(model, test_loader, normalization, directory / "evaluation", device, metadata)
        write_json(directory / "status.json", dict(metadata, status="complete", relative_l2=metrics["relative_l2"]))
        return metrics
    finally:
        train_data.close()
        test_data.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    config = json.load(sys.stdin)
    directory = run_directory(config, args.model)
    try:
        execute(config, args.model, resume=args.resume, evaluate_only=args.evaluate_only)
        return 0
    except BaseException as exc:
        error = {"status": "failed", "model": args.model,
                 "error": str(exc), "traceback": traceback.format_exc()}
        write_json(directory / "last_attempt_error.json", error)
        if read_json(directory / "status.json").get("status") != "complete":
            write_json(directory / "status.json", error)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
