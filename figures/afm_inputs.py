"""Read completed AFM evaluations and final weights for offline figures only."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys

import torch
import yaml

from figure_output import output_directory, save_figure

START = {"darcy": 0, "airfoil": 2290, "navier_stokes": 1000}


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1],
                        help="AFM source checkout (defaults to this repository)")
    parser.add_argument("--runs", type=Path, help="Trusted AFM outputs directory (default: REPO/outputs)")
    parser.add_argument("--out", type=Path, required=True, help="Destination outside the repository")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--selection", choices=("paper", "local"), default="local",
                        help="Use fixed example IDs or rank the local evaluation CSVs")
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    args.runs = (args.runs or args.repo / "outputs").resolve()
    args.out = output_directory(parser, args.out, args.repo, args.runs)
    if not (args.repo / "src/afm/__init__.py").is_file():
        parser.error("--repo must point to the AFM source checkout")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.repo / "src"))
    import afm
    if not Path(afm.__file__).resolve().is_relative_to(args.repo / "src"):
        raise RuntimeError("A different installation of afm is already loaded")
    return args


def _run(args, task, variant):
    root = args.runs if variant == "main" else args.runs / "experiments"
    return root / task / variant / f"seed_{args.seed}"


def errors(args, task, variant):
    """Return unscaled whole-field or whole-trajectory errors by source ID."""
    base = _run(args, task, variant)
    if task == "navier_stokes":
        path, columns = base / "per_sample.csv", ("sample_id", "single_frame")
    else:
        path = base / "evaluation/test_per_sample.csv"
        columns = "sample_index", "relative_l2"
    scores = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(columns):
            raise ValueError(f"Expected {columns} in {path}")
        for row in reader:
            index, value = int(row[columns[0]]), float(row[columns[1]])
            if index in scores or not math.isfinite(value) or value < 0:
                raise ValueError(f"Duplicate sample or invalid error at {index} in {path}")
            scores[index] = value
    if set(scores) != set(range(START[task], START[task] + 200)):
        raise ValueError(f"Expected the complete 200-sample {task} test split at {path}")
    # Catch ranking files copied from a different run when the evaluation summary is available.
    summary = path.with_name("metrics.json")
    if summary.is_file():
        record = json.loads(summary.read_text(encoding="utf-8"))
        expected = {"seed": args.seed, "variant": variant}
        if task == "navier_stokes":
            expected.update(epoch=500, initial_frame=10, forecast_steps=10)
            mean = record["scores"][variant]
        else:
            expected.update(task=task, checkpoint_epoch=500)
            record.setdefault("variant", "main")
            mean = record["relative_l2"]
        if (any(record.get(k) != v for k, v in expected.items())
                or not math.isclose(statistics.fmean(scores.values()), mean)):
            raise ValueError(f"Evaluation metadata or mean error disagrees with {path}")
    return scores


def _case(args, task, variant, index):
    from afm import build_model
    from afm.data.normalization import normalization_from_state

    if index not in range(START[task], START[task] + 200):
        raise ValueError(f"Sample {index} outside {task} test split")
    folder = _run(args, task, variant)
    if (folder / "failure.json").exists():
        raise ValueError(f"Unresolved experiment failure at {folder}")
    path = folder / "last.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Supply the completed run for {task}/{variant}: {path}")
    if task == "navier_stokes":
        from afm.transfer import configuration, _restore
        from afm.ns.data import load_data
        if variant != "single_frame":
            raise ValueError("Layer profiles require the single-frame model")
        config = configuration(variant)
        model = build_model(config, seed=args.seed)
        state = _restore(path, config, args.seed, model)
        if state["epoch"] != 500:
            raise ValueError("Expected the epoch 500 single-frame checkpoint")
        normalizer = normalization_from_state(state["normalization"])
        test = load_data(config)[1]
        # Saved times are one-based. Use frame 10, not frame 11.
        initial = test[index - START[task], 9].clone()
        x = normalizer.encode_input(initial[None, None])
        return model.eval(), x, initial.numpy(), None, normalizer

    from afm.ablations import derive_config
    from afm.training.checkpoint import read_checkpoint, load_last
    config = yaml.safe_load((args.repo / "configs" / f"{task}.yaml").read_text(encoding="utf-8"))
    if variant != "main":
        config = derive_config(config, variant)
    # AFM training checkpoints also contain serialized optimizer and RNG states.
    # Only point --runs at your own trusted results.
    state = read_checkpoint(path)
    saved = state["config"]
    if (state["seed"] != args.seed or saved["task"] != task or state["epoch"] != 500
            or saved["training"]["epochs"] != 500 or state["global_step"] != 125000
            or saved.get("ablation", {}).get("variant", "main") != variant):
        raise ValueError(f"Unexpected checkpoint or training schedule: {path}")
    model = build_model(config, seed=args.seed)
    load_last(path, model=model, config=config, payload=state, restore_rng=False)
    if task == "airfoil":
        from afm.airfoil.data import AirfoilDataset
        test = AirfoilDataset(config, "test", normalization=state["normalization"], repo_root=args.repo)
        try:
            sample = test[index - test.start]
            normalizer = test.normalizer
            x = sample["input"][None]
            physical = sample["coordinates"].numpy()
            target = normalizer.decode_target(sample["target"])[0].numpy()
        finally:
            test.close()
    else:
        from afm.data.provenance import collect_data_manifest, inspect_data_source, reference_sources

        normalizer = normalization_from_state(state["normalization"])
        path = args.repo / config["data"]["test_file"]
        record = inspect_data_source(path, repo_root=args.repo, references=reference_sources(args.repo),
                                     darcy_split="test")
        if record["verification"] == "unverified":
            collect_data_manifest(config, repo_root=args.repo)
        fields = torch.load(path, map_location="cpu", weights_only=True)
        initial = fields["x"][index].float()
        x = normalizer.encode_input(initial[None, None])
        physical = initial.numpy()
        target = fields["y"][index].float().numpy()
    return model.eval(), x, physical, target, normalizer


@torch.inference_mode()
def load_case(args, task, variant, index):
    return _case(args, task, variant, index)[:4]


@torch.inference_mode()
def field(args, task, variant, index):
    model, x, physical, target, normalizer = _case(args, task, variant, index)
    prediction = normalizer.decode_target(model(x))[0, 0].numpy()
    return physical, target, prediction


def write_figure(fig, out, name):
    save_figure(fig, out, name, dpi=350, bbox_inches="tight", pad_inches=0.055, facecolor="white")
