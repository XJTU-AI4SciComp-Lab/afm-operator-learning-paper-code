"""Small CPU checks of the Table 3 and 4 model changes and run lifecycle."""

import copy
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from afm import build_model
from afm.ablations import derive_config, run, variants_for
from afm.cli import train
from afm.data.normalization import fit_temporal_normalization
from afm.ns import data as ns_data
from afm.ns import experiment as ns


ROOT = Path(__file__).resolve().parents[1]


def small_config(task):
    config = yaml.safe_load((ROOT / "configs" / f"{task}.yaml").read_text(encoding="utf-8"))
    config["model"].update(channels=4, depth=1, spatial_shape=[4, 4], padding=int(task == "darcy"))
    config["training"].update(batch_size=2, epochs=2, num_workers=0, pin_memory=False)
    config["data"].update(train_samples=4, test_samples=2)
    return config


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_variant_isolation_and_initialization(self):
        config = small_config("darcy")
        initial = copy.deepcopy(config)
        before = torch.get_rng_state()
        main = build_model(config, seed=42)
        for variant in variants_for("darcy"):
            with self.subTest(variant=variant):
                model = build_model(derive_config(config, variant), seed=42)
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                self.assertEqual(config, initial)
                self.assertEqual(model.semantic_spec()["ablation"]["variant"], variant)
                block, source = model.blocks[0], main.blocks[0]
                self.assertTrue(torch.equal(block.output_mlp[0].weight, source.output_mlp[0].weight))
                if variant.startswith("experts_"):
                    self.assertEqual(block.spectral.experts, int(variant.split("_")[1]))
                if variant == "symmetric":
                    self.assertIs(block.gate.sin, block.gate.sout)
                if variant == "direct":
                    generator = torch.Generator().manual_seed(42 + 1000)
                    expected = torch.rand(4, 4, 5, 3, generator=generator, dtype=torch.cfloat) / 16
                    self.assertTrue(torch.equal(block.spectral.weight, expected))
                if variant == "nogate":
                    self.assertEqual(list(block.gate.parameters()), [])
                if variant.startswith("reciprocal_exp"):
                    hidden = torch.ones(2, 4, 5, 5)
                    log_gate = source.gate.sin(hidden)
                    if variant.endswith("_tanh"):
                        log_gate = log_gate.tanh()
                    a, b = block.gate(hidden)
                    self.assertTrue(torch.equal(a, torch.exp(log_gate)))
                    self.assertTrue(torch.equal(b, torch.exp(-log_gate)))
        with self.assertRaises(ValueError):
            derive_config(small_config("navier_stokes"), "experts_2")
        with self.assertRaises(ValueError):
            derive_config(config, "experts_4")

    def test_fixed_features_follow_each_physical_grid(self):
        for task in ("darcy", "navier_stokes"):
            cfg = derive_config(small_config(task), "fixed_rff")
            gate = build_model(cfg, seed=42).blocks[0].gate
            axis = torch.arange(5) / 3 if task == "darcy" else torch.arange(4) / 4
            points = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1)
            projection = torch.randn(2, 2, generator=torch.Generator().manual_seed(0))
            phase = 2 * torch.pi * (points @ projection.T)
            expected = torch.cat((phase.sin(), phase.cos()), dim=-1).permute(2, 0, 1)
            torch.testing.assert_close(gate.features[0], expected)
            other = build_model(cfg, seed=44).blocks[0].gate
            self.assertTrue(torch.equal(other.features, gate.features))
            for side in gate(torch.randn(2, 4, len(axis), len(axis))):
                self.assertTrue(torch.equal(side[0], side[1]))

    def test_full_grid_and_feature_queries_agree(self):
        conv = build_model(small_config("darcy")).blocks[0].spectral
        matrices = conv.mix_features(conv.rff_features_grid)
        self.assertTrue(torch.equal(matrices.reshape(5, 3, 4, 4).permute(2, 3, 0, 1), conv._kernel()))
        torch.testing.assert_close(conv.components()[0], conv._kernel())
        torch.testing.assert_close(conv.mix_features(conv.rff_features_grid[:3]), matrices[:3])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "configs").mkdir()
        generator = torch.Generator().manual_seed(7)
        for task in ("darcy", "navier_stokes"):
            config = small_config(task)
            if task == "darcy":
                for split, n in (("train", 4), ("test", 2)):
                    path = self.root / f"{split}.pt"
                    torch.save({name: torch.rand(n, 4, 4, generator=generator) for name in ("x", "y")}, path)
                    config["data"][f"{split}_file"] = str(path)
            (self.root / "configs" / f"{task}.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        values = torch.randn(6, 20, 4, 4, generator=generator)
        ns_split = values[:4], values[4:], fit_temporal_normalization(values[:4])
        for mock in (patch.object(train, "ROOT", self.root), patch.object(ns_data, "load_data", return_value=ns_split)):
            mock.start()
            self.addCleanup(mock.stop)

    def test_every_variant_can_train_restore_and_score(self):
        for task in ("darcy", "navier_stokes"):
            for variant in variants_for(task):
                with self.subTest(task=task, variant=variant), redirect_stdout(io.StringIO()):
                    args = task, variant, 42
                    result = run(*args, device="cpu", resume=True)
                    scored = run(*args, device="cpu", evaluate=True)
                    self.assertEqual(scored["variant"], variant)
                    self.assertEqual(scored["task"], task)
                    key = "relative_l2" if task == "darcy" else "mean_joint_relative_l2"
                    self.assertEqual(result[key], scored[key])
                    directory = self.root / "outputs/experiments" / task / variant / "seed_42"
                    self.assertTrue((directory / "last.pt").is_file())
                    per_sample = "evaluation/test_per_sample.csv" if task == "darcy" else "per_sample.csv"
                    with (directory / per_sample).open(encoding="utf-8") as stream:
                        self.assertEqual(len(list(csv.DictReader(stream))), 2)
                    with self.assertRaises(FileExistsError):
                        run(*args, device="cpu")
        self.assertEqual({path.name for path in (self.root / "outputs").iterdir()}, {"experiments"})

    def test_interruption_resume_and_failed_evaluation(self):
        for task, module, method in (("darcy", train, "train_batch"), ("navier_stokes", ns, "training_step")):
            with self.subTest(task=task), redirect_stdout(io.StringIO()):
                args = task, "reciprocal_exp", 43
                directory = self.root / "outputs/experiments" / task / "reciprocal_exp/seed_43"
                original = getattr(module, method)

                def interrupt(*a, **kw):
                    if (directory / "last.pt").exists():
                        raise FloatingPointError("non-finite loss")
                    return original(*a, **kw)

                with patch.object(module, method, side_effect=interrupt), self.assertRaises(FloatingPointError):
                    run(*args, device="cpu")
                failure = directory / "failure.json"
                state = json.loads(failure.read_text(encoding="utf-8"))
                self.assertEqual(state["phase"], "training")
                self.assertTrue(state["non_finite"])
                with self.assertRaises(FloatingPointError):
                    run(*args, device="cpu", evaluate=True)
                self.assertEqual(json.loads(failure.read_text(encoding="utf-8")), state)
                result = run(*args, device="cpu", resume=True)
                self.assertEqual(result.get("checkpoint_epoch", result.get("epoch")), 2)
                self.assertFalse(failure.exists())

                if task == "navier_stokes":
                    error = FloatingPointError("non-finite score")
                    with patch.object(ns, "score_dataset", side_effect=error), self.assertRaises(FloatingPointError):
                        run(*args, device="cpu", evaluate=True)
                    self.assertEqual(json.loads(failure.read_text(encoding="utf-8"))["phase"], "evaluation")
                    run(*args, device="cpu", evaluate=True)
                    self.assertFalse(failure.exists())
