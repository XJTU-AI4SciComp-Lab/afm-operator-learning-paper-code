"""Compute the mean and sample standard deviation across the three paper seeds."""

import csv
import json
import math
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TASKS = ("darcy", "airfoil", "pipe", "navier_stokes", "burgers")
SEEDS = (42, 43, 44)


def print_summary(task=None, *, reference=False):
    tasks = (task,) if task else TASKS
    records = {}
    if reference:
        with (ROOT / "results" / "reference.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                key = (row["task"], int(row["seed"]))
                if key in records:
                    raise ValueError(f"Duplicate reference entry: {key}")
                records[key] = int(row["test_samples"]), float(row["relative_l2"])

    print("Task             Seeds     Mean (x1000)  Sample SD (x1000)")
    for name in tasks:
        values = []
        for seed in SEEDS:
            if reference:
                count, value = records[name, seed]
            else:
                directory = ROOT / "outputs" / name
                if name == "navier_stokes":
                    path = directory / f"seed_{seed}" / "metrics.json"
                else:
                    path = directory / "main" / f"seed_{seed}" / "evaluation" / "metrics.json"
                if not path.is_file():
                    raise SystemExit(f"Missing {path}. Evaluate all three seeds for {name} first.")
                metric = json.loads(path.read_text(encoding="utf-8"))
                if int(metric["seed"]) != seed:
                    raise ValueError(f"Unexpected evaluation seed in {path}")
                if name == "navier_stokes":
                    count, value = metric["n_test"], metric["mean_joint_relative_l2"]
                else:
                    count, value = metric["test_count"], metric["relative_l2"]
            expected = 1000 if name == "burgers" else 200
            if count != expected or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid result for {name}, seed {seed}")
            values.append(value * 1000)
        print(f"{name:16} 42/43/44  {statistics.mean(values):12.3f}  {statistics.stdev(values):17.3f}")
