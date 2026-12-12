"""Evaluate AFM final checkpoints on the configured paper test set."""

import argparse
import json
from pathlib import Path

from afm.cli.train import ROOT, _load_yaml, _run_directory
from afm.evaluation import evaluate_run
from afm.evaluation.outputs import external_checkpoint_output
from afm.training.checkpoint import read_checkpoint


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--seed", action="append", type=int, help="select a seed; may be repeated")
    parser.add_argument("--checkpoint", type=Path, help="explicit final checkpoint for one seed")
    parser.add_argument("--device", help="override the device, e.g. cpu or cuda:0")
    args = parser.parse_args(argv)
    config_path = (ROOT / args.config).resolve()
    config = _load_yaml(config_path)
    path = (ROOT / args.checkpoint).resolve() if args.checkpoint is not None else None
    seeds = args.seed or config["seeds"]
    if path is not None:
        if args.seed is None:
            seeds = [read_checkpoint(path)["seed"]]
        if len(seeds) != 1:
            parser.error("--checkpoint evaluates one seed")
    for seed in seeds:
        run_dir = _run_directory(config, seed)
        external_output = None
        if path is not None and path != (run_dir / "last.pt").resolve():
            external_output = external_checkpoint_output(ROOT / config.get("output_root", "outputs"), config["task"], seed, path)
        result = evaluate_run(config_path, run_dir, checkpoint=path, device=args.device,
                              expected_seed=seed, external_output=external_output)
        output = external_output[0] if external_output else run_dir / "evaluation"
        print(json.dumps({"metrics": str(output / "metrics.json"),
                          "seed": seed, "relative_l2": result["relative_l2"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
