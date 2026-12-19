import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
from torch import nn

from ..data import Normalization, Trajectories, fit_normalization, inspect_data
from ..evaluate import relative_metrics, rollout
from ..protocol import (ROOT, canonical_hash, compatible_sources, execution_for, inside_output,
                        load_config, plan, read_json, source_manifest, validate_config)
from ..sources import BUNDLED, SOURCES, check_sources
from ..training import backward_batch, physical_relative_l2, seed_everything


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_plan_is_read_only_and_budget_fixed(self):
        config = load_config()
        before = sorted(str(x) for x in ROOT.rglob("*") if x.is_file())
        result = plan(config)
        after = sorted(str(x) for x in ROOT.rglob("*") if x.is_file())
        self.assertEqual(before, after)
        self.assertEqual(len(result["runs"]), 14)
        self.assertEqual(result["total_updates_per_model"], 141000)
        self.assertEqual(result["pair_uses_per_model"], 180000000)

    def test_paper_chunk_sizes_and_explicit_override(self):
        config = load_config()
        expected = {"transolver": 128, "linearno": 64, "lno": 64}
        for item in plan(config)["runs"]:
            name = item["model"]
            self.assertEqual(item["pair_chunk_size"], expected.get(name, 1280))
            self.assertEqual(execution_for(config, name)["pair_chunk_size"], item["pair_chunk_size"])
        config["models"] = ["lno", "transolver", "fno"]
        config["execution"]["pair_chunk_size"] = 32
        self.assertEqual([item["pair_chunk_size"] for item in plan(config)["runs"]], [32] * 3)

    def test_invalid_chunk_overrides_are_rejected(self):
        for changes in ({"lno": 0}, {"unknown": 64}, {"lsm": 64}, {"unet": 64}):
            config = load_config()
            config["execution"]["pair_chunk_size"].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_config(config)

    def test_checkpoint_compatibility_is_limited_to_reviewed_sources(self):
        current = source_manifest()
        pair = read_json(ROOT / "compatible_sources.json")
        self.assertEqual(pair["current"], canonical_hash(current))
        self.assertNotEqual(pair["previous"], pair["current"])
        self.assertTrue(compatible_sources(current, current))
        self.assertFalse(compatible_sources({**current, "training.py": "changed"}, current))

    def test_only_paper_models_and_external_files_are_checked(self):
        from ..protocol import MODEL_NAMES
        self.assertEqual(set(MODEL_NAMES), set(SOURCES))
        self.assertEqual(set(MODEL_NAMES), set(read_json(ROOT / "configs/model_specs.json")))
        self.assertEqual(len(BUNDLED), 9)
        from ..models.external import fixed_hpm_basis
        self.assertEqual(fixed_hpm_basis().shape, (256, 32))
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", AFM_BURGERS_SOURCES=tmp):
            check_sources(BUNDLED)
            with self.assertRaises(FileNotFoundError):
                check_sources(["mwt"])
            source = Path(tmp, "amfno", "AM_FNO.py")
            source.parent.mkdir()
            source.write_text("raise RuntimeError()", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                check_sources(["amfno"])

    def test_protocol_and_output_guards(self):
        for section, key, value in [("training", "epochs", 1), ("training", "batch_size", 16),
                                    ("data", "train_samples", 10), ("evaluation", "rollout_steps", 1)]:
            config = load_config()
            config[section][key] = value
            with self.assertRaises(ValueError):
                validate_config(config)
        with self.assertRaises(ValueError):
            inside_output(ROOT.parent / "forbidden.pt")
        config = load_config()
        config["execution"]["pair_chunk_size"] = 64
        with self.assertRaises(ValueError):
            validate_config(config)
        config["models"] = ["fno", "gnot"]
        validate_config(config)

    def test_normalization_matches_afm_float32_operation_order(self):
        normal = Normalization(0.0034123456789, 0.6412076787074911)
        value = torch.linspace(-2, 2, 17)
        mean = torch.as_tensor(normal.mean, dtype=value.dtype)
        std = torch.as_tensor(normal.std, dtype=value.dtype)
        self.assertTrue(torch.equal(normal.encode(value), (value - mean) / (std + 1e-5)))
        self.assertTrue(torch.equal(normal.decode(value), value * (std + 1e-5) + mean))

    def test_normalization_train_only_and_hdf5_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.hdf5"
            values = np.arange(4 * 3 * 8, dtype=np.float32).reshape(4, 3, 8)
            with h5py.File(path, "w") as handle:
                handle["tensor"] = values
            normal = fit_normalization(path, 3, chunk=2)
            self.assertAlmostEqual(normal.mean, values[:3].astype(np.float64).mean(), places=12)
            self.assertAlmostEqual(normal.std, values[:3].astype(np.float64).std(), places=12)
            with h5py.File(path, "r+") as handle:
                handle["tensor"][3] = 1e9
            self.assertEqual(normal, fit_normalization(path, 3, chunk=1))
            dataset = Trajectories(path, 1, 3)
            self.assertEqual(dataset[0]["index"], 1)
            self.assertIsNone(dataset.__getstate__()["_handle"])
            dataset.close()
            self.assertEqual(tuple(dataset[1]["trajectory"].shape), (3, 8, 1))
            dataset.close()

    def test_chunked_gradient_matches_complete_physical_objective(self):
        seed_everything()
        trajectory = torch.randn(3, 4, 7, 1) + 2
        normal = Normalization(.3, .7)
        full = nn.Sequential(nn.Linear(1, 8), nn.GELU(), nn.Linear(8, 1))
        chunked = copy.deepcopy(full)
        encoded = normal.encode(trajectory)
        target = encoded[:, 1:].reshape(9, 7, 1)
        expected = physical_relative_l2(full(encoded[:, :-1].reshape(9, 7, 1)), target, normal)
        expected.backward()
        actual = backward_batch(chunked, trajectory, normal, pair_chunk_size=4, recompute=True)
        self.assertAlmostEqual(actual, float(expected.detach()), places=6)
        for p, q in zip(full.parameters(), chunked.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=2e-6, atol=2e-7)

    def test_checkpoint_preserves_batchnorm_buffers_and_gradients(self):
        class BNModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.Sequential(nn.Conv1d(1, 4, 3, padding=1), nn.BatchNorm1d(4), nn.Tanh(), nn.Conv1d(4, 1, 1))
            def forward(self, x):
                return self.layers(x.transpose(1, 2)).transpose(1, 2)
        seed_everything()
        direct = BNModel()
        checkpointed = copy.deepcopy(direct)
        value = torch.randn(2, 3, 17, 1) + 1
        norm = Normalization(0, 1)
        backward_batch(direct, value, norm, pair_chunk_size=4, recompute=False)
        backward_batch(checkpointed, value, norm, pair_chunk_size=4, recompute=True)
        for (_, a), (_, b) in zip(direct.named_buffers(), checkpointed.named_buffers()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for a, b in zip(direct.parameters(), checkpointed.parameters()):
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            backward_batch(checkpointed, value, norm, pair_chunk_size=3)

    def test_rollout_is_autonomous_and_metric_is_full_trajectory(self):
        class Increment(nn.Module):
            def forward(self, x):
                return x + .25
        norm = Normalization(.5, 2)
        truth = torch.zeros(2, 5, 3, 1)
        truth[:, 1:] = 99  # Deliberately irrelevant to model inputs.
        prediction = rollout(Increment(), truth, norm)
        expected = norm.decode(norm.encode(truth[0, 0]) + .25 * torch.arange(1, 5)[:, None, None])
        torch.testing.assert_close(prediction[0], expected)
        target = np.array([1., 10.]).reshape(1, 2, 1, 1)
        p = np.zeros_like(target)
        p[:, 0] = 1
        overall, steps = relative_metrics(p, target)
        self.assertAlmostEqual(overall[0], 10 / np.sqrt(101))
        self.assertNotAlmostEqual(overall[0], steps.mean())


if __name__ == "__main__":
    unittest.main()
