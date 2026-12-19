"""Single-frame Navier–Stokes experiments from the Table 2 note and Table 5."""

import math
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, RandomSampler

from afm.data.normalization import fit_temporal_normalization, normalization_from_state
from afm.ns.__main__ import run_lock, select_device
from afm.ns.data import load_config, load_data
from afm.ns.experiment import _atomic, _json, _prepare, _protocol_config, _restore_rng, _rng_state
from afm.training.protocol import train_batch
from afm.training.schedules import build_optimizer_scheduler, updates_per_epoch
from .evaluation import report, score
from .models import build_operator


ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "outputs" / "experiments" / "navier_stokes"
VARIANTS = ("single_frame", "transfer_afm", "transfer_fno")
FORMAT = "afm-ns-single-frame-v1"


def configuration(variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown single-frame experiment {variant!r}")
    config = load_config()
    options = yaml.safe_load((ROOT / "configs/transfer/navier_stokes.yaml").read_text(encoding="utf-8"))
    settings = options["variants"][variant]
    n = settings["train_grid"]
    single = variant == "single_frame"
    if n != (64 if single else 32) or settings["prenorm"] is not single:
        raise ValueError(f"Wrong training grid or pre-normalization for {variant}")
    config.update(variant=variant, history=1, initial_frame=10, eval_batch_size=settings["eval_batch_size"],
                  output_root=f"outputs/experiments/navier_stokes/{variant}")
    config["training"]["window_chunk_size"] = options["window_chunk_size"]
    model = config["model"]
    model.update(input_channels=1, spatial_shape=[n, n], prenorm=settings["prenorm"])
    if variant == "transfer_fno":
        del model["kernel"], model["gate"]
        model.update(type="fno", modes=settings["modes"], projection_channels=settings["projection_channels"])
    return config


def _restore(path, config, seed, model):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["format"] != FORMAT or state["seed"] != seed
            or _protocol_config(state["config"]) != _protocol_config(config)):
        raise ValueError("Checkpoint seed, experiment or training protocol differs")
    training = config["training"]
    batches = updates_per_epoch(config["data"]["train_samples"], training["batch_size"])
    epoch = state["epoch"]
    if (not 1 <= epoch <= training["epochs"] or len(state["history"]) != epoch
            or state["history"][-1]["epoch"] != epoch or state["history"][-1]["updates"] != epoch * batches
            or state["scheduler"]["last_epoch"] != epoch * batches
            or state["scheduler"]["total_steps"] != training["epochs"] * batches):
        raise ValueError("Checkpoint epoch and optimizer schedule disagree")
    model.load_state_dict(state["model"])
    return state


def _train(directory, config, seed, device, model, train, normalizer, state):
    settings = config["training"]
    # RandomSampler uses the checkpointed global RNG. A separate generator
    # keeps loader initialization independent of the training permutation.
    fields = normalizer.encode_input(train).unsqueeze(2)
    loader = DataLoader(fields, batch_size=settings["batch_size"], sampler=RandomSampler(fields),
                        generator=torch.Generator().manual_seed(seed))
    optimizer, scheduler, _ = build_optimizer_scheduler(model, config, len(loader))
    history = []
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history = state["history"]
        _restore_rng(state["rng"], device)
        _json(directory / "history.json", history)
    stats = normalizer.state_dict()
    _json(directory / "resolved_config.json", {"seed": seed, "config": config, "normalization": stats})
    for epoch in range(len(history) + 1, settings["epochs"] + 1):
        total = 0.0
        for batch in loader:
            # K=1 includes every adjacent pair, with one update per four trajectories.
            loss = train_batch(model, optimizer, scheduler, batch, task="navier_stokes", k=1,
                               device=device, normalization=stats, grad_clip=settings["grad_clip"],
                               window_chunk_size=settings["window_chunk_size"])
            total += len(batch) * loss
        mean = total / len(train)
        history.append({"epoch": epoch, "updates": scheduler.last_epoch, "loss": mean,
                        "learning_rate": optimizer.param_groups[0]["lr"]})
        payload = {
            "format": FORMAT, "seed": seed, "config": config, "epoch": epoch, "history": history,
            "model": model.state_dict(), "normalization": stats, "rng": _rng_state(device),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        }
        _atomic(directory / "last.pt", lambda path: torch.save(payload, path))
        _json(directory / "history.json", history)
        print(f"{config['variant']} seed {seed} epoch {epoch}/{settings['epochs']} loss {mean:.8g}", flush=True)


def run(variant, seed, *, resume=False, evaluate=False, device="auto"):
    """Train or resume one seed and score its final weights, or only re-evaluate."""
    if resume and evaluate:
        raise ValueError("Choose either resume or evaluation")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be a uint32 integer")
    config = configuration(variant)
    device = select_device(device)
    directory = OUTPUT / variant / f"seed_{seed}"
    checkpoint = directory / "last.pt"
    if evaluate and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    with run_lock(directory):
        if checkpoint.exists() and not (resume or evaluate):
            raise FileExistsError(f"{checkpoint} exists. Use --resume to continue.")
        if not checkpoint.is_file() and any((directory / name).exists() for name in ("metrics.json", "history.json")):
            raise FileNotFoundError(f"Run has existing results but no checkpoint at {checkpoint}")
        _prepare(seed)
        model = build_operator(config, seed, device)
        state = _restore(checkpoint, config, seed, model) if checkpoint.is_file() else None
        if evaluate and state["epoch"] != config["training"]["epochs"]:
            raise ValueError("Evaluation requires the final epoch")
        train, test, normalizer = load_data(config)
        if variant != "single_frame":
            train = train[..., ::2, ::2].contiguous()
            normalizer = fit_temporal_normalization(train)
        if state is not None:
            saved = normalization_from_state(state["normalization"])
            expected = normalizer.state_dict()["input"]
            if (not saved.enabled or saved.kind != normalizer.kind
                    or not all(math.isclose(state["normalization"][side][key], value, rel_tol=1e-11, abs_tol=1e-12)
                               for side in ("input", "target") for key, value in expected.items())):
                raise ValueError("Checkpoint normalization differs from the training split")
            normalizer = saved
        if not evaluate:
            _train(directory, config, seed, device, model, train, normalizer, state)
        errors = score(model, test, normalizer, config, device)
        return report(directory, config, seed, errors)
