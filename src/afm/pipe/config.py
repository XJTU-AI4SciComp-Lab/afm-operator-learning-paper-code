"""Pipe-only protocol checks, with no changes to existing task defaults."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from afm.config import boolean, nonnegative_int, positive_int

ROOT = Path(__file__).resolve().parents[3]


def load_config(path: Path) -> dict[str, Any]:
    import yaml
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("config root must be a mapping")
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    for name in ("data", "model", "training"):
        if not isinstance(config.get(name), dict):
            raise ValueError(f"{name} must be a mapping")
    for name in ("checkpoint", "evaluation"):
        if name in config and not isinstance(config[name], dict):
            raise ValueError(f"{name} must be a mapping")
    if config.get("task") != "pipe":
        raise ValueError("Pipe entry requires task: pipe")
    for section in (config, config.get("data", {})):
        if any(key.startswith("valid") for key in section):
            raise ValueError("Pipe has no validation set or validation switches")
    if "time" in config:
        raise ValueError("Pipe is a static task and has no time/K stages")
    data, model, training = (config[name] for name in ("data", "model", "training"))
    boolean(model.get("prenorm", False), "model.prenorm")
    if "window_chunk_size" in training:
        raise ValueError("Pipe is static and does not use temporal window_chunk_size")
    if not isinstance(data.get("root"), str) or not data["root"]:
        raise ValueError("data.root must name the directory containing X/Y/Q")
    if any(key in data for key in ("file", "train_file", "test_file")):
        raise ValueError("Pipe uses data.root and the three full X/Y/Q files")
    train = positive_int(data.get("train_samples"), "data.train_samples")
    positive_int(data.get("test_samples"), "data.test_samples")
    start = nonnegative_int(data.get("test_start", 1000), "data.test_start")
    if train > start:
        raise ValueError("Pipe train/test ranges overlap")
    boolean(data.get("normalization", False), "data.normalization")
    if positive_int(model.get("input_channels"), "model.input_channels") != 2:
        raise ValueError("Pipe input_channels must be 2 (physical X/Y)")
    if positive_int(model.get("output_channels"), "model.output_channels") != 1:
        raise ValueError("Pipe output_channels must be 1 (horizontal velocity u_x)")
    shape = model.get("spatial_shape")
    if not isinstance(shape, (list, tuple)) or len(shape) != 2:
        raise ValueError("Pipe spatial_shape must contain two dimensions")
    if any(positive_int(value, "model.spatial_shape") < 2 for value in shape):
        raise ValueError("Pipe requires a two-dimensional structured grid")
    if model.get("coordinate_embedding", "grid") != "grid":
        raise ValueError("Pipe appends logical grid coordinates to physical X/Y")
    for key in ("epochs", "batch_size"):
        positive_int(training.get(key), "training." + key)
    nonnegative_int(training.get("num_workers", 0), "training.num_workers")
    boolean(training.get("pin_memory", False), "training.pin_memory")
    if boolean(training.get("drop_last", False), "training.drop_last"):
        raise ValueError("Pipe drop_last must be false: every training sample is used")
    if training.get("optimizer", "AdamW") != "AdamW" or training.get("loss", "relative_l2") != "relative_l2":
        raise ValueError("Pipe requires AdamW and physical relative_l2")
    if type(training.get("grad_clip")) not in (int, float) or training["grad_clip"] != 1:
        raise ValueError("training.grad_clip must be 1")
    for key in ("learning_rate", "weight_decay"):
        value = training.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (key == "learning_rate" and value == 0):
            raise ValueError(f"invalid training.{key}")
    scheduler = training.get("scheduler", {})
    if scheduler.get("type") != "OneCycleLR":
        raise ValueError("Pipe requires OneCycleLR")
    pct = scheduler.get("pct_start", 0.3)
    if type(pct) not in (int, float) or not 0 < pct < 1:
        raise ValueError("scheduler.pct_start must be between zero and one")
    for key, default in (("div_factor", 25), ("final_div_factor", 10000)):
        value = scheduler.get(key, default)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"invalid scheduler.{key}")
    boolean(scheduler.get("cycle_momentum", False), "scheduler.cycle_momentum")
    checkpoint = config.get("checkpoint", {})
    evaluation = config.get("evaluation", {})
    if checkpoint.get("filename", "last.pt") != "last.pt" or evaluation.get("checkpoint", "last.pt") != "last.pt":
        raise ValueError("Pipe saves and evaluates last.pt only")
    positive_int(checkpoint.get("save_every_epochs", 1), "checkpoint.save_every_epochs")
    if evaluation.get("metrics", ["relative_l2"]) != ["relative_l2"]:
        raise ValueError("Pipe metric must be relative_l2")
    seeds = config.get("seeds", [42])
    if not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be a non-empty list without duplicates")
    for seed in seeds:
        if nonnegative_int(seed, "seed") >= 2**32:
            raise ValueError("seed must be a uint32 integer")
    name = config.get("run_name")
    if not isinstance(name, str) or not name or name in {".", ".."} or any(c in name for c in '/\\:'):
        raise ValueError("run_name must be a single portable directory name")
    out = Path(config.get("output_root", "outputs"))
    if out.is_absolute() or ".." in out.parts:
        raise ValueError("output_root must stay inside the repository")


def run_directory(config: dict[str, Any], seed: int) -> Path:
    path = (ROOT / config.get("output_root", "outputs") / "pipe" / config["run_name"] / f"seed_{seed}").resolve()
    path.relative_to(ROOT.resolve())
    return path
