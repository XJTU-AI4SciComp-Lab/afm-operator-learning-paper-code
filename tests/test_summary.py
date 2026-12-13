"""Check that paper summaries combine only comparable evaluations."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from afm import summary


TASKS = ("darcy", "airfoil", "pipe", "navier_stokes", "burgers")


def write_result(root, task, seed):
    directory = root / "outputs" / task
    value = (seed - 41) / 1000
    if task == "navier_stokes":
        directory = directory / f"seed_{seed}"
        directory.mkdir(parents=True)
        metric = {"format": "afm-ns-10to1-v1", "seed": seed, "epoch": 500, "n_test": 200,
                  "checkpoint": "last.pt", "mean_joint_relative_l2": value,
                  "per_step_mean_relative_l2": [value] * 10}
        with (directory / "per_sample.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "joint_relative_l2", *[f"frame_{i}" for i in range(11, 21)]])
            writer.writerows([index, *([value] * 11)] for index in range(1000, 1200))
    else:
        directory = directory / "main" / f"seed_{seed}" / "evaluation"
        directory.mkdir(parents=True)
        start = {"darcy": 0, "airfoil": 2290, "pipe": 2110, "burgers": 9000}[task]
        count = 1000 if task == "burgers" else 200
        split = {"split": "test", "start": start, "stop": start + count, "count": count,
                 "source_samples": start + count}
        metric = {"task": task, "seed": seed, "checkpoint_epoch": 500, "test_count": count,
                  "data_split": split, "relative_l2": value}
        if task in ("airfoil", "pipe"):
            split["target_channel"] = 4 if task == "airfoil" else 0
        elif task == "burgers":
            split["source_shape"] = [10000, 41, 256]
            metric["per_step_relative_l2"] = [value] * 40
    path = directory / "metrics.json"
    path.write_text(json.dumps(metric), encoding="utf-8")
    return path


class SummaryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        patched = patch.object(summary, "ROOT", root)
        patched.start()
        self.addCleanup(patched.stop)
        self.paths = {(task, seed): write_result(root, task, seed)
                      for task in TASKS for seed in (42, 43, 44)}

    def test_all_tasks_report_mean_and_sample_standard_deviation(self):
        with redirect_stdout(io.StringIO()) as output:
            summary.print_summary()
        rows = [line.split() for line in output.getvalue().splitlines()[1:]]
        self.assertEqual(rows, [[task, "42/43/44", "2.000", "1.000"] for task in TASKS])

    def test_rejects_incompatible_seed_results(self):
        cases = [
            ("airfoil", {"data_split": {"start": 1000, "stop": 1200}}),
            ("pipe", {"data_split": {"start": 1000, "stop": 1200}}),
            ("pipe", {"data_split": {"target_channel": 4}}),
            ("airfoil", {"task": "pipe"}), ("darcy", {"seed": 42}),
            ("darcy", {"checkpoint_epoch": 499}), ("darcy", {"test_count": 199}),
            ("darcy", {"relative_l2": float("nan")}), ("darcy", {"relative_l2": -0.01}),
            ("burgers", {"per_step_relative_l2": [0.002] * 39}),
            ("burgers", {"data_split": {"source_shape": [10000, 40, 256]}}),
            ("navier_stokes", {"format": "unknown"}),
            ("navier_stokes", {"epoch": 499}), ("navier_stokes", {"n_test": 199}),
            ("navier_stokes", {"per_step_mean_relative_l2": [0.002] * 9}),
        ]
        for task, changes in cases:
            with self.subTest(task=task, changes=changes), redirect_stdout(io.StringIO()):
                path = self.paths[task, 43]
                original = path.read_text(encoding="utf-8")
                metric = json.loads(original)
                if "data_split" in changes:
                    metric["data_split"].update(changes["data_split"])
                else:
                    metric.update(changes)
                path.write_text(json.dumps(metric), encoding="utf-8")
                try:
                    with self.assertRaises(ValueError):
                        summary.print_summary(task)
                finally:
                    path.write_text(original, encoding="utf-8")

    def test_rejects_incompatible_ns_csv_even_with_correct_count(self):
        path = self.paths["navier_stokes", 43].with_name("per_sample.csv")
        original = path.read_text(encoding="utf-8")
        other_seed = self.paths["navier_stokes", 42].with_name("per_sample.csv")
        cases = {
            "duplicate sample": original.replace("\n1100,", "\n1101,"),
            "wrong frames": original.replace("frame_11", "frame_10"),
            "different seed": other_seed.read_text(encoding="utf-8"),
        }
        for label, records in cases.items():
            with self.subTest(label=label), redirect_stdout(io.StringIO()):
                path.write_text(records, encoding="utf-8")
                with self.assertRaises(ValueError):
                    summary.print_summary("navier_stokes")
