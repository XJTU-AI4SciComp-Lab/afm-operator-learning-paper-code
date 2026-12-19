"""Compute the mean and sample standard deviation across the three paper seeds."""

import csv
import json
import math
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
# These are the Table 2 test indices, independent of any local YAML edits.
TEST_RANGES = {
    "darcy": (0, 200),
    "airfoil": (2290, 2490),
    "pipe": (2110, 2310),
    "navier_stokes": (1000, 1200),
    "burgers": (9000, 10000),
}
TASKS = tuple(TEST_RANGES)
SEEDS = (42, 43, 44)
FINAL_EPOCH = 500


def _check_fields(path, record, **expected):
    if not isinstance(record, dict):
        raise ValueError(f"Missing or invalid evaluation metadata in {path}")
    for key, value in expected.items():
        actual = record.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"Expected {key}={value!r} in {path}, got {actual!r}")


def _valid_error(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _check_steps(path, values, steps):
    if not isinstance(values, list) or len(values) != steps or not all(map(_valid_error, values)):
        raise ValueError(f"Expected {steps} per-step relative L2 errors in {path}")


def _check_ns_samples(path, start, stop, mean_error):
    # The NS metrics file records the protocol and count, but only the CSV
    # identifies the test trajectories and the frames scored for each one.
    if not path.is_file():
        raise ValueError(f"Missing {path}. Keep the per-sample CSV or re-evaluate the checkpoint.")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = csv.reader(handle)
        header = ["sample_id", "joint_relative_l2", *[f"frame_{i}" for i in range(11, 21)]]
        if next(rows, None) != header:
            raise ValueError(f"Expected Navier–Stokes forecast frames 11–20 in {path}")
        errors = []
        for index in range(start, stop):
            row = next(rows, [])
            if len(row) != len(header) or row[0] != str(index):
                raise ValueError(f"Expected test sample {index} with all forecast frames in {path}")
            error = float(row[1])
            if not _valid_error(error):
                raise ValueError(f"Invalid joint error for sample {index} in {path}")
            errors.append(error)
        if next(rows, None) is not None:
            raise ValueError(f"Unexpected extra test samples in {path}")
    # Detect a CSV copied from another seed, even when all sample IDs match.
    if not _valid_error(mean_error) or not math.isclose(statistics.fmean(errors), mean_error):
        raise ValueError(f"Mean joint error in {path} does not match metrics.json")


def _read_result(task, seed, variant="main"):
    start, stop = TEST_RANGES[task]
    count = stop - start
    directory = ROOT / "outputs" / task
    if variant != "main":
        directory = ROOT / "outputs" / "experiments" / task / variant
    elif task != "navier_stokes":
        directory = directory / "main"
    directory = directory / f"seed_{seed}"
    if task != "navier_stokes":
        directory = directory / "evaluation"
    path = directory / "metrics.json"
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Evaluate all three seeds for {task} first.")
    metric = json.loads(path.read_text(encoding="utf-8"))
    _check_fields(path, metric, seed=seed)
    if variant != "main":
        _check_fields(path, metric, task=task, variant=variant)
    elif metric.get("variant", "main") != "main":
        raise ValueError(f"Unexpected ablation in the main results at {path}")
    if task == "navier_stokes":
        # This format is specific to the ten-frame history model.
        _check_fields(path, metric, format="afm-ns-10to1-v1", epoch=FINAL_EPOCH, n_test=count)
        _check_steps(path, metric.get("per_step_mean_relative_l2"), 10)
        value = metric.get("mean_joint_relative_l2")
        _check_ns_samples(directory / "per_sample.csv", start, stop, value)
        return value

    _check_fields(path, metric, task=task, checkpoint_epoch=FINAL_EPOCH, test_count=count)
    split = metric.get("data_split")
    _check_fields(path, split, split="test", start=start, stop=stop, count=count)
    if task in ("airfoil", "pipe"):
        _check_fields(path, split, source_samples=stop, target_channel=4 if task == "airfoil" else 0)
    elif task == "burgers":
        # A 40-step forecast within 41 frames can only start at frame zero.
        _check_fields(path, split, source_shape=[10000, 41, 256])
        _check_steps(path, metric.get("per_step_relative_l2"), 40)
    return metric.get("relative_l2")


def main_reference():
    records = {}
    with (ROOT / "results" / "reference.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["task"], int(row["seed"]))
            if key in records:
                raise ValueError(f"Duplicate reference entry: {key}")
            name, seed = key
            if name not in TEST_RANGES or seed not in SEEDS:
                raise ValueError(f"Unexpected reference entry: {key}")
            start, stop = TEST_RANGES[name]
            if int(row["test_samples"]) != stop - start:
                raise ValueError(f"Invalid reference test count for {name}, seed {seed}")
            records[key] = float(row["relative_l2"])
    return records


def print_summary(task=None, *, reference=False):
    tasks = (task,) if task else TASKS
    records = main_reference() if reference else {}

    print("Task             Seeds     Mean (x1000)  Sample SD (x1000)")
    for name in tasks:
        values = []
        for seed in SEEDS:
            value = records.get((name, seed)) if reference else _read_result(name, seed)
            if not _valid_error(value):
                raise ValueError(f"Invalid result for {name}, seed {seed}")
            values.append(value * 1000)
        print(f"{name:16} 42/43/44  {statistics.mean(values):12.3f}  {statistics.stdev(values):17.3f}")
