"""Pure-standard-library planning, identity checks and isolated output paths."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
OUTPUT_ROOT = PROJECT / "outputs"
MODEL_NAMES = ("fno", "ffno", "uno", "lsm", "transolver", "linearno", "lno",
               "oformer", "mwt", "mgno", "unet", "amfno", "hpm", "gnot")
FORMAL_TRAINING = {
    "epochs": 500, "batch_size": 32, "drop_last": False, "K": 1,
    "optimizer": "AdamW", "learning_rate": 0.001, "weight_decay": 0.0001,
    "grad_clip": 1.0, "loss": "physical_relative_l2",
    "scheduler": {"type": "OneCycleLR", "pct_start": 0.3, "div_factor": 25,
                  "final_div_factor": 10000, "cycle_momentum": False}}
FORMAL_DATA = {"train_samples": 9000, "test_samples": 1000, "frames": 41,
               "spatial_points": 256, "time_step": 0.05,
               "split": "first_train_last_test", "normalization_eps": 1e-5}
FORMAL_EVALUATION = {"rollout_steps": 40, "initial_frame": 0, "checkpoint": "last.pt"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def source_manifest():
    result = {"sources.json": sha256(ROOT / "sources.json")}
    for base in (ROOT, ROOT / "models", ROOT / "configs"):
        paths = base.glob("*.py") if base == ROOT else base.rglob("*")
        for path in paths:
            if path.is_file() and path.suffix in {".py", ".json", ".npy"} and "__pycache__" not in path.parts:
                result[path.relative_to(ROOT).as_posix()] = sha256(path)
    return dict(sorted(result.items()))


def safe_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", name) or name in {".", ".."}:
        raise ValueError("experiment name must be a simple directory name")
    return name


def inside_output(path):
    path = Path(path).resolve()
    base = OUTPUT_ROOT.resolve()
    path.relative_to(base)
    return path


def write_json(path, value):
    path = inside_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def load_config(path=None):
    config = read_json(path or ROOT / "configs/burgers.json")
    validate_config(config)
    return config


def execution_for(config, model):
    """Resolve paper defaults or an explicit --pair-chunk for one worker."""
    execution = config["execution"].copy()
    chunks = execution["pair_chunk_size"]
    if isinstance(chunks, dict):
        execution["pair_chunk_size"] = chunks.get(model, chunks["default"])
    return execution


def validate_config(config):
    if config.get("schema_version") != 1 or config.get("seed") != 42:
        raise ValueError("This formal comparison is fixed to schema 1 and seed42")
    safe_name(config.get("run_name"))
    selected = config.get("models")
    if not isinstance(selected, list) or not selected or len(set(selected)) != len(selected) or any(x not in MODEL_NAMES for x in selected):
        raise ValueError("models must be a nonempty unique subset of the 14 paper baselines")
    if config.get("training") != FORMAL_TRAINING:
        raise ValueError("Formal AFM training protocol is frozen; use --smoke for a synthetic update")
    for section, ignored, expected in (("data", {"file"}, FORMAL_DATA), ("evaluation", {"batch_size"}, FORMAL_EVALUATION)):
        actual = {k:v for k,v in config.get(section, {}).items() if k not in ignored}
        if actual != expected:
            raise ValueError(f"Formal {section} protocol differs from the fixed AFM comparison")
    execution = config.get("execution", {})
    if set(execution) != {"precision", "amp", "tf32", "device", "num_workers", "pair_chunk_size", "activation_checkpointing"}:
        raise ValueError("Unknown or missing execution keys")
    if not isinstance(config.get("data", {}).get("file"), str) or not config["data"]["file"]:
        raise ValueError("data.file must be a nonempty path")
    for key, value in {"precision": "fp32", "amp": False, "tf32": False}.items():
        if execution.get(key) != value:
            raise ValueError(f"execution.{key} must be {value}")
    if type(execution["num_workers"]) is not int or execution["num_workers"] < 0:
        raise ValueError("Invalid execution.num_workers")
    chunks = execution["pair_chunk_size"]
    if not isinstance(chunks, dict):
        chunks = {"default": chunks}
    if "default" not in chunks or set(chunks) - {"default", *MODEL_NAMES}:
        raise ValueError("Expected a default and known model names in execution.pair_chunk_size")
    if any(type(n) is not int or n < 1 for n in chunks.values()):
        raise ValueError("Invalid execution.pair_chunk_size")
    if type(execution.get("activation_checkpointing")) is not bool:
        raise ValueError("activation_checkpointing must be boolean")
    if type(config["evaluation"].get("batch_size")) is not int or config["evaluation"]["batch_size"] < 1:
        raise ValueError("evaluation.batch_size must be positive")
    for model in {"lsm", "unet"}.intersection(selected):
        if execution_for(config, model)["pair_chunk_size"] < 1280:
            raise ValueError("LSM/U-Net BatchNorm requires all 1280 state pairs in the normal batch")
    return config


def data_path(config):
    value = Path(config["data"]["file"]).expanduser()
    return (value if value.is_absolute() else ROOT / value).resolve()


def suite_directory(config):
    return inside_output(OUTPUT_ROOT / safe_name(config["run_name"]))


def run_directory(config, model):
    if model not in MODEL_NAMES:
        raise ValueError(model)
    return inside_output(suite_directory(config) / model / "seed_42")


def scientific_protocol(config):
    return {"schema_version": 1, "seed": 42,
            "data": {k:v for k,v in config["data"].items() if k != "file"},
            "training": config["training"],
            "evaluation": {k:v for k,v in config["evaluation"].items() if k != "batch_size"},
            "model_configurations": read_json(ROOT / "configs/model_specs.json")}


def identity(config, model, dataset, sources):
    return canonical_hash({"protocol": scientific_protocol(config), "model": model,
                           "data": dataset, "source_code": sources})


def compatible_sources(saved, current):
    """Accept only identical sources or the reviewed pair of complete release manifests."""
    if saved == current:
        return True
    pair = read_json(ROOT / "compatible_sources.json")
    return pair == {"previous": canonical_hash(saved), "current": canonical_hash(current)}


def plan(config, *, resume=False, evaluate_only=False):
    validate_config(config)
    plans = []
    for model in config["models"]:
        directory = run_directory(config, model)
        checkpoint = directory / "last.pt"
        occupied = directory.exists() and any(directory.iterdir())
        if evaluate_only:
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Evaluation needs {checkpoint}")
            action = "evaluate"
        elif resume:
            if occupied and not checkpoint.is_file():
                raise ValueError(f"Nonempty run without checkpoint: {directory}; use a new experiment")
            action = "resume" if checkpoint.is_file() else "train"
        else:
            action = "occupied" if occupied else "train"
        plans.append({"model": model, "seed": 42, "action": action, "run_dir": str(directory),
                      "pair_chunk_size": execution_for(config, model)["pair_chunk_size"]})
    return {"read_only": True, "data": str(data_path(config)), "data_exists": data_path(config).is_file(),
            "updates_per_epoch": math.ceil(9000 / 32), "total_updates_per_model": 141000,
            "pair_uses_per_model": 180000000, "runs": plans}
