"""Run the fourteen paper baselines for PDEBench Burgers, seed 42."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "burgers"

from .protocol import MODEL_NAMES, ROOT, data_path, load_config, plan, suite_directory, validate_config
from .sources import BUNDLED, check_sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", action="store_true", help="Show the run plan without writing files (default).")
    action.add_argument("--smoke", action="store_true", help="Make one synthetic update per selected model.")
    action.add_argument("--train", action="store_true", help="Train and evaluate at epoch 500.")
    action.add_argument("--evaluate-only", action="store_true", help="Evaluate existing final checkpoints.")
    action.add_argument("--report", action="store_true", help="Summarize all local baseline runs.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--models", nargs="+", choices=MODEL_NAMES, help="Default: all fourteen.")
    selection.add_argument("--bundled", action="store_true", help="Select the nine bundled models.")
    parser.add_argument("--sources", type=Path, help="Local source directory or JSON file map for external models.")
    parser.add_argument("--data", type=Path, help="Override the prepared HDF5 path.")
    parser.add_argument("--device", help="Default: auto (first visible CUDA device, otherwise CPU). Smoke tests default to CPU.")
    parser.add_argument("--resume", action="store_true", help="Continue training from the last complete epoch.")
    parser.add_argument("--pair-chunk", type=int, help="Pairs per forward pass. LSM and U-Net require 1280.")
    parser.add_argument("--experiment", help="Optional independent run directory name under outputs/.")
    args = parser.parse_args()
    if args.resume and not args.train:
        parser.error("--resume requires --train")
    config = load_config()
    if args.sources:
        os.environ["AFM_BURGERS_SOURCES"] = str(args.sources.expanduser().resolve())
    if args.data:
        config["data"]["file"] = str(args.data.expanduser().resolve())
    if args.models:
        config["models"] = args.models
    if args.bundled:
        config["models"] = BUNDLED
    if args.device:
        config["execution"]["device"] = args.device
    if args.experiment:
        config["run_name"] = args.experiment
    if args.pair_chunk is not None:
        config["execution"]["pair_chunk_size"] = args.pair_chunk
    try:
        validate_config(config)
        if args.report:
            from .report import collect
            print(json.dumps(collect(config), indent=2))
            return
        if args.train or args.evaluate_only or args.smoke:
            check_sources(config["models"])
        if args.smoke:
            from .smoke import smoke
            device = args.device or "cpu"
            if device == "auto":
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            smoke(config["models"], device)
            return
        proposed = plan(config, resume=args.resume, evaluate_only=args.evaluate_only)
        if not (args.train or args.evaluate_only):
            for item in proposed["runs"]:
                item["requires_local_sources"] = item["model"] not in BUNDLED
            print(json.dumps(proposed, indent=2))
            return
        if not data_path(config).is_file():
            parser.error(f"Missing {data_path(config)}. Prepare Burgers first or supply --data.")
        for item in proposed["runs"]:
            if item["action"] == "occupied":
                parser.error(f"Existing run {item['run_dir']}. Use --resume or a new --experiment.")
    except (ValueError, OSError) as error:
        parser.error(str(error))

    directory = suite_directory(config)
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".running.lock"
    try:
        handle = lock.open("x", encoding="utf-8")
    except FileExistsError:
        parser.error(f"Run lock exists at {lock}. Check its PID before removing a stale lock.")
    try:
        with handle:
            handle.write(str(os.getpid()))
        for item in proposed["runs"]:
            command = [sys.executable, "-B", str(ROOT / "worker.py"), "--model", item["model"]]
            if item["action"] == "resume":
                command.append("--resume")
            if item["action"] == "evaluate":
                command.append("--evaluate-only")
            result = subprocess.run(command, input=json.dumps(config), text=True)
            if result.returncode:
                return result.returncode
        from .report import collect
        collect(config)
        print(directory / "summary.csv")
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
