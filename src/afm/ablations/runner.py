"""Run one variant and one seed in an isolated experiment directory."""

import json

from afm.cli import train
from afm.evaluation import evaluate_run
from afm.ns import data as ns_data
from afm.ns import experiment as ns
from afm.ns.__main__ import run_lock, select_device

from .config import derive_config, variants_for


def run(task, variant, seed, *, resume=False, evaluate=False, device="auto"):
    """Train and score a Table 3/4 model, or score an existing final checkpoint."""
    if resume and evaluate:
        raise ValueError("Choose either resume or evaluation")
    if variant not in variants_for(task):
        raise ValueError(f"Unsupported {task} ablation {variant!r}")
    seed = train._seed_value(seed, "seed")
    path = train.ROOT / "configs" / f"{task}.yaml"
    base = ns_data.load_config(path) if task == "navier_stokes" else train._load_yaml(path)
    if base["task"] != task:
        raise ValueError(f"Expected {task} in {path}")
    config = derive_config(base, variant)
    device = select_device(device)
    directory = train._run_directory(config, seed)
    checkpoint = directory / "last.pt"
    failure = directory / "failure.json"

    # A sibling lock keeps the new-run directory empty for the Darcy trainer.
    with run_lock(directory.parent / ".locks" / directory.name):
        restore = resume and checkpoint.is_file()
        if evaluate and failure.is_file():
            prior = json.loads(failure.read_text(encoding="utf-8"))
            if prior.get("phase") == "training" and prior.get("non_finite") is True:
                # A partial checkpoint cannot supply a final score. Keep the original failure.
                raise FloatingPointError(f"Training failed before final evaluation: {prior['error']}")
        if evaluate and not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        if not evaluate and not restore and directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {directory}. Resume its checkpoint.")
        phase = "evaluation" if evaluate else "training"
        try:
            if task == "darcy":
                config["device"] = str(device)
                if not evaluate:
                    train.run(path, seeds=[seed], resume=checkpoint if restore else None,
                              config_override=config, evaluate_after=False)
                phase = "evaluation"
                metrics = evaluate_run(path, directory, expected_seed=seed, config_override=config)
            else:
                # Use the same checksum-verified file, split and train-only statistics as the main runs.
                train_data, test_data, normalizer = ns_data.load_data(config)
                if not evaluate:
                    ns.train(config, seed, device, directory, train_data, test_data, normalizer,
                             resume=restore, evaluate_after=False)
                phase = "evaluation"
                metrics = ns.evaluate(config, seed, device, directory, test_data)
        except Exception as exc:
            # PyTorch's non-finite gradient-norm check raises RuntimeError.
            non_finite = isinstance(exc, FloatingPointError) or (
                isinstance(exc, RuntimeError) and "non-finite" in str(exc).lower()
            )
            if non_finite or (directory.is_dir() and not failure.exists()):
                directory.mkdir(parents=True, exist_ok=True)
                ns._json(failure, {"task": task, "variant": variant, "seed": seed, "phase": phase,
                                   "non_finite": non_finite, "error": f"{type(exc).__name__}: {exc}"})
            if non_finite and not isinstance(exc, FloatingPointError):
                raise FloatingPointError(str(exc)) from exc
            raise
        failure.unlink(missing_ok=True)
        return metrics
