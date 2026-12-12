"""CPU acceptance tests for the AFM 10-frame training and evaluation paths."""

import copy
import csv
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from afm.data.normalization import FieldNormalizer
from afm.ns.data import load_config
from afm.ns.experiment import _checkpoint, _write_scores, score_dataset, teacher_windows, train, training_step, training_timing


def physical_normalizer():
    # A nonzero offset makes physical and normalized relative errors distinct.
    stats = {"mean": 9.0, "std": 2.0, "eps": 0.0}
    return FieldNormalizer(kind="temporal_global", enabled=True,
                           input_stats=stats, target_stats=stats)


class TracedStep(torch.nn.Module):
    """Predict the last input frame plus a fixed or learnable offset."""

    def __init__(self, offset):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.tensor(float(offset)))
        self.windows = []

    def forward(self, history):
        self.windows.append(history.detach().clone())
        return history[:, -1:] + self.offset


class ProtocolTests(unittest.TestCase):
    def test_moved_checkpoint_keeps_dataset_and_training_identity(self):
        config = load_config()
        archived = copy.deepcopy(config)
        archived["data"]["file"] = "data/NavierStokes_V1e-5_N1200_T20.mat"
        archived["output_root"] = "outputs"
        state = {
            "format": "afm-ns-10to1-v1", "seed": 42, "config": archived,
            "epoch": 500, "updates": 125000, "train_count": 1000,
            "scheduler": {"total_steps": 125000, "last_epoch": 125000},
        }
        with patch("afm.ns.experiment.torch.load", return_value=state):
            self.assertIs(_checkpoint("last.pt", config, 42), state)
            self.assertIs(_checkpoint("last.pt", {**config, "seeds": [42]}, 42), state)
            with self.assertRaises(ValueError):
                _checkpoint("last.pt", config, 7)
            for section, key, new_value in (
                ("data", "sha256", "different"), ("training", "batch_size", 32),
            ):
                different = copy.deepcopy(config)
                different[section][key] = new_value
                with self.subTest(key=key), self.assertRaises(ValueError):
                    _checkpoint("last.pt", different, 42)

    def test_ten_true_windows_and_one_training_update(self):
        normalizer = physical_normalizer()
        # Each of the four trajectories has a disjoint range of frame values.
        frames = torch.arange(1, 21) + 30 * torch.arange(4)[:, None]
        data = frames.float().reshape(4, 20, 1, 1)
        expected_x = torch.stack([data[i, j:j + 10] for i in range(4) for j in range(10)])
        expected_y = torch.stack([data[i, j + 10:j + 11] for i in range(4) for j in range(10)])
        x, y = teacher_windows(data)
        torch.testing.assert_close(x, expected_x)
        torch.testing.assert_close(y, expected_y)

        model = TracedStep(offset=0)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        start_epoch = scheduler.last_epoch
        loss = training_step(model, data, normalizer, optimizer, scheduler,
                             chunk_size=7, grad_clip=1e6)
        # The one-frame persistence model misses each positive target by 1.
        # In model space, d(physical prediction)/d(offset) = 2.
        expected_loss = sum(1 / (11 + j + 30 * i) for i in range(4) for j in range(10)) / 40
        self.assertAlmostEqual(float(loss), expected_loss, places=6)
        self.assertAlmostEqual(model.offset.item(), 0.01 * 2 * expected_loss, places=7)
        self.assertEqual(scheduler.last_epoch, start_epoch + 1)

        # An activation checkpoint may record the same chunk twice.
        seen = {tuple(row.flatten().tolist()) for chunk in model.windows for row in chunk}
        expected = {tuple(row.flatten().tolist()) for row in normalizer.encode_input(expected_x)}
        self.assertEqual(seen, expected)

    def test_rollout_feedback_and_future_target_isolation(self):
        normalizer = physical_normalizer()
        model = TracedStep(offset=3)
        # Real history increases by 2. A +3 normalized prediction increases
        # the physical field by 6 at each step, starting from the last real 20.
        history = torch.arange(2, 21, 2, dtype=torch.float32)
        predictions = 20 + 6 * torch.arange(1, 11)
        series = torch.cat([history, predictions]).reshape(1, 20, 1, 1)
        altered = series.clone()
        altered[:, 10:] += 1000
        reference_windows = []
        for trajectories in (series, altered):
            model.windows.clear()
            joint, steps = score_dataset(model, trajectories, normalizer,
                                         device="cpu", batch_size=1)
            self.assertEqual(len(model.windows), 10)
            for step, window in enumerate(model.windows):
                expected = normalizer.encode_input(series[:, step:step + 10])
                torch.testing.assert_close(window, expected, rtol=0, atol=0)
            if not reference_windows:
                reference_windows = model.windows.copy()
                torch.testing.assert_close(joint, torch.zeros_like(joint))
                torch.testing.assert_close(steps, torch.zeros_like(steps))
            else:
                for window, reference in zip(model.windows, reference_windows):
                    torch.testing.assert_close(window, reference, rtol=0, atol=0)
                truth = altered[0, 10:, 0, 0]
                expected_joint = 1000 * math.sqrt(10) / torch.linalg.vector_norm(truth).item()
                self.assertAlmostEqual(joint.item(), expected_joint, places=6)
                torch.testing.assert_close(steps[0].double(), (1000 / truth).double())

    def test_joint_physical_l2_and_equal_sample_weight(self):
        normalizer = physical_normalizer()
        model = TracedStep(offset=0)
        fields = torch.tensor([[1.0, 0.0], [0.0, 30.0], [3.0, 4.0]])
        trajectories = fields[:, None, None, :].repeat(1, 20, 1, 1)
        trajectories[0, -1, 0, 0] = 10.0
        trajectories[1, 10:, 0, 1] = 10.0
        # The last batch has one sample. Its score must retain unit weight.
        joint, steps = score_dataset(model, trajectories, normalizer,
                                     device="cpu", batch_size=2)
        expected_joint = [9 / math.sqrt(9 + 100), 2.0, 0.0]
        torch.testing.assert_close(joint.double(), torch.tensor(expected_joint, dtype=torch.float64))
        self.assertAlmostEqual(joint.mean().item(), sum(expected_joint) / 3, places=6)
        expected_steps = torch.zeros(3, 10, dtype=steps.dtype)
        expected_steps[0, -1] = 0.9
        expected_steps[1] = 2.0
        torch.testing.assert_close(steps, expected_steps)

        # Exercise the same summary/CSV path used by the final checkpoint.
        # Capture serialized files in memory to keep this check side-effect free.
        files = {}
        config = {"training": {"batch_size": 2}, "data": {"train_samples": 1000}}
        with patch("afm.ns.experiment._text", side_effect=files.__setitem__), redirect_stdout(io.StringIO()):
            report = _write_scores(config, 42, 500, Path("."), model, trajectories, normalizer, "cpu")
        self.assertAlmostEqual(report["mean_joint_relative_l2"], sum(expected_joint) / 3, places=6)
        self.assertEqual(report["n_test"], 3)
        self.assertGreater(report["evaluation_seconds"], 0)
        self.assertEqual(json.loads(files[Path("metrics.json")])["evaluation_seconds"], report["evaluation_seconds"])
        torch.testing.assert_close(torch.tensor(report["per_step_mean_relative_l2"]), expected_steps.mean(0))
        rows = list(csv.DictReader(io.StringIO(files[Path("per_sample.csv")])))
        self.assertEqual([int(row["sample_id"]) for row in rows], [1000, 1001, 1002])
        for row, expected in zip(rows, expected_joint):
            self.assertAlmostEqual(float(row["joint_relative_l2"]), expected, places=6)

    def test_measured_training_time_survives_resume(self):
        config = load_config()
        config["training"]["epochs"] = 5
        config["data"].update(train_samples=4, test_samples=1)
        trajectories = torch.arange(1, 81, dtype=torch.float32).reshape(4, 20, 1, 1)
        normalizer = physical_normalizer()
        with tempfile.TemporaryDirectory() as folder, \
                patch("afm.ns.experiment.build_model", side_effect=lambda *args, **kwargs: TracedStep(0)), \
                redirect_stdout(io.StringIO()):
            directory = Path(folder)
            args = (config, 42, "cpu", directory, trajectories, trajectories[:1], normalizer)
            train(*args, stop_after_epoch=1)
            checkpoint = directory / "last.pt"
            first = torch.load(checkpoint, weights_only=True)["history"][0]
            self.assertGreater(first["epoch_time_seconds"], 0)
            train(*args, resume=True, stop_after_epoch=2)
            state = torch.load(checkpoint, weights_only=True)
            history = state["history"]
            self.assertEqual(history, json.loads((directory / "history.json").read_text()))
            self.assertEqual(history[0], first)
            self.assertEqual(training_timing(history)["total_training_seconds"],
                             first["epoch_time_seconds"] + history[1]["epoch_time_seconds"])

            # Simulate an older checkpoint whose first epoch had no timer.
            del history[0]["epoch_time_seconds"]
            untimed = training_timing(history[:1])
            self.assertEqual(untimed["timed_epochs"], 0)
            self.assertIsNone(untimed["mean_epoch_time_seconds"])
            self.assertIsNone(untimed["total_training_seconds"])
            torch.save(state, checkpoint)
            train(*args, resume=True, stop_after_epoch=3)
            resumed = json.loads((directory / "history.json").read_text())
            self.assertEqual(resumed[1], history[1])
            summary = training_timing(resumed)
            self.assertEqual(summary["completed_epochs"], 3)
            self.assertEqual(summary["timed_epochs"], 2)
            measured = sum(row["epoch_time_seconds"] for row in resumed[1:])
            self.assertAlmostEqual(summary["measured_training_seconds"], measured)
            self.assertAlmostEqual(summary["mean_epoch_time_seconds"], measured / 2)
            self.assertIsNone(summary["total_training_seconds"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
