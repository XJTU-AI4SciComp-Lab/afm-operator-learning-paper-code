"""Score each test sample in physical units using the training checkpoint."""

import copy
import csv
import json
import statistics
from pathlib import Path

import torch

from afm.cli.train import ROOT, _device, _load_yaml
from afm.config import positive_int
from afm.config.evaluation import validate_evaluation_config
from afm.data.loaders import build_dataloader, close_dataloader
from afm.data.normalization import decode_tensor
from afm.data.provenance import collect_data_manifest
from afm.models import build_model
from afm.training.checkpoint import load_last, read_checkpoint
from afm.utils.runtime import configure_runtime
from .metrics import per_sample_relative_l2, rollout_predictions


def _geometry_loader(config, path, payload, model, device):
    if config["task"] == "airfoil":
        from afm.airfoil import checkpoint, data
        from afm.airfoil.config import validate_config
    else:
        from afm.pipe import checkpoint, data
        from afm.pipe.config import validate_config

    validate_config(config)
    # Check the files, geometry and original split registered with these weights.
    # The paper scores the same weights on a separately specified test interval.
    original = copy.deepcopy(config)
    original["data"]["test_start"] = payload["config"]["data"].get("test_start", 1000)
    original["data"]["test_samples"] = payload["config"]["data"]["test_samples"]
    manifest = data.collect_manifest(original)
    checkpoint.check_data_identity(payload, manifest)
    checkpoint.restore(path, model=model, config=config, payload=payload, device=device)
    return data.build_loader(config, "test", normalization=payload["normalization"])


def _score(model, loader, config, normalization, device):
    errors, sample_ids, per_step = [], [], []
    task = config["task"]
    if task == "burgers":
        _, start, steps = validate_evaluation_config(config)[0]
    offset = loader.dataset.global_start
    with torch.inference_mode():
        for batch in loader:
            if task == "burgers":
                prediction, target = rollout_predictions(model, batch.to(device), start, steps)
                ids = range(offset + len(errors), offset + len(errors) + len(target))
            else:
                inputs = batch["input"].to(device)
                target = batch["target"].to(device)
                prediction = model(inputs)
                ids = batch["source_index"].tolist()
            prediction = decode_tensor(prediction, normalization)
            target = decode_tensor(target, normalization)
            values = per_sample_relative_l2(prediction, target)
            if not torch.isfinite(values).all():
                raise FloatingPointError("Non-finite test relative L2")
            if task == "burgers":
                step_errors = per_sample_relative_l2(prediction.flatten(0, 1), target.flatten(0, 1))
                per_step.append(step_errors.reshape(len(target), steps).cpu())
            errors.extend(values.cpu().tolist())
            sample_ids.extend(ids)
    count = config["data"]["test_samples"]
    if count != len(errors) or sample_ids != list(range(offset, offset + count)):
        raise RuntimeError("Test evaluation did not cover the configured samples exactly once")
    result = {"task": task, "test_count": count, "relative_l2": statistics.fmean(errors)}
    if per_step:
        result["per_step_relative_l2"] = torch.cat(per_step).double().mean(0).tolist()
    return result, sample_ids, errors


def evaluate_run(config_path, run_dir, *, checkpoint=None, device=None, expected_seed=None,
                 external_output: tuple[Path, str] | None = None, config_override=None):
    config = copy.deepcopy(config_override) if config_override is not None else _load_yaml(Path(config_path))
    if device is not None:
        config["device"] = device
    configure_runtime(config)
    device = _device(config)
    path = Path(checkpoint) if checkpoint is not None else Path(run_dir) / "last.pt"
    payload = read_checkpoint(path)
    seed = payload["seed"]
    if expected_seed is not None and seed != expected_seed:
        raise ValueError(f"Requested seed {expected_seed} differs from checkpoint seed {seed}")
    task = config["task"]
    if payload["config"]["task"] != task:
        raise ValueError("Checkpoint and requested task differ")
    if payload["config"].get("ablation") != config.get("ablation"):
        raise ValueError("Checkpoint and requested ablation differ")
    if payload["epoch"] != config["training"]["epochs"]:
        raise ValueError("Paper evaluation requires the final configured training epoch")
    model = build_model(config, device=device, seed=seed).eval()
    evaluation = config.get("evaluation", {})
    config["training"]["batch_size"] = positive_int(
        evaluation.get("batch_size", 2 if task in {"airfoil", "pipe"} else config["training"]["batch_size"]),
        "evaluation.batch_size",
    )
    # Sequential testing does not require the training process pool.
    config["training"]["num_workers"] = 0
    if task in {"airfoil", "pipe"}:
        loader = _geometry_loader(config, path, payload, model, device)
    else:
        validate_evaluation_config(config)
        collect_data_manifest(config, repo_root=ROOT)
        load_last(path, model=model, config=config, payload=payload, device=device, restore_rng=False)
        loader = build_dataloader(config, "test", shuffle=False, normalization=payload["normalization"])
    try:
        result, sample_ids, errors = _score(model, loader, config, payload["normalization"], device)
        result["seed"] = seed
        if "ablation" in config:
            result["variant"] = config["ablation"]["variant"]
        result["checkpoint_epoch"] = payload["epoch"]
        result["data_split"] = loader.dataset.split_metadata
        output = Path(run_dir) / "evaluation"
        if external_output is not None:
            output, result["checkpoint_sha256"] = external_output
        output.mkdir(parents=True, exist_ok=True)
        with (output / "test_per_sample.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_index", "relative_l2"])
            writer.writerows(zip(sample_ids, errors))
        (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return result
    finally:
        close_dataloader(loader)
