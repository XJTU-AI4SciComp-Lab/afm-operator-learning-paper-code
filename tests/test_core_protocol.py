"""Regression checks for cross-machine checkpoints and the paper geometry split."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from afm import AFMOperator, build_model
from afm.airfoil import config as airfoil_config
from afm.airfoil import data as airfoil_data
from afm.cli import evaluate as evaluate_cli
from afm.cli import train
from afm.evaluation.core import evaluate_run
from afm.training.checkpoint import load_last, read_checkpoint


ROOT = Path(__file__).resolve().parents[1]


class PublicProtocolTests(unittest.TestCase):
    def test_airfoil_weights_score_a_different_held_out_interval(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rng = np.random.default_rng(7)
            for key, filename in airfoil_data.FILES.items():
                shape = (6, 5, 4, 4) if key == "Q" else (6, 4, 4)
                np.save(folder / filename, rng.random(shape, dtype=np.float32))
            cfg = yaml.safe_load((ROOT / "configs/airfoil.yaml").read_text(encoding="utf-8"))
            cfg.update(device="cpu", seeds=[42])
            cfg["data"].update(root=str(folder), train_samples=2, test_start=2, test_samples=2)
            cfg["model"].update(channels=2, depth=1, spatial_shape=[4, 4], padding=0)
            cfg["training"].update(epochs=1, batch_size=2, num_workers=0, pin_memory=False)
            config_path = folder / "airfoil.yaml"
            config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            with patch.object(airfoil_config, "ROOT", folder):
                train.main(["--config", str(config_path)])
            run = folder / "outputs/airfoil/main/seed_42"
            ckpt = run / "last.pt"
            # Evaluating a file outside the run preserves the main result.
            official = run / "evaluation/metrics.json"
            previous = official.read_bytes()
            external = folder / "other.pt"
            external.write_bytes(ckpt.read_bytes())
            digest = hashlib.sha256(external.read_bytes()).hexdigest()
            with patch.object(train, "ROOT", folder), patch.object(evaluate_cli, "ROOT", folder):
                evaluate_cli.main(["--config", str(config_path), "--checkpoint", str(external), "--seed", "42"])
            scored = folder / "outputs/checkpoint_evaluations/airfoil/seed_42" / digest
            self.assertEqual(json.loads((scored / "metrics.json").read_text())["checkpoint_sha256"], digest)
            self.assertTrue((scored / "test_per_sample.csv").is_file())
            self.assertEqual(official.read_bytes(), previous)

            weights = read_checkpoint(ckpt)
            self.assertEqual(weights["global_step"], 1)
            self.assertEqual(weights["scheduler"]["last_epoch"], 1)
            self.assertEqual(weights["config"]["airfoil_data_identity"]["ranges"]["test"], [2, 4])

            cfg["data"]["test_start"] = 4
            config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            out = folder / "paper_eval"
            metrics = evaluate_run(config_path, out, checkpoint=ckpt, expected_seed=42)
            with (out / "evaluation/test_per_sample.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(row["sample_index"]) for row in rows], [4, 5])
            self.assertAlmostEqual(metrics["relative_l2"], np.mean([float(row["relative_l2"]) for row in rows]))
            self.assertEqual(json.loads((out / "evaluation/metrics.json").read_text())["test_count"], 2)

            # Loading checks both the saved coordinate bytes and their meaning.
            # A correctly recorded, single-ULP deviation is portable; tampering is rejected.
            model = build_model(cfg, seed=42)
            self.assertIsInstance(model, AFMOperator)
            grid = weights["model"]["coordinate_grid"].clone()
            grid[0, 0, 1, 0] = torch.nextafter(grid[0, 0, 1, 0], torch.tensor(1.0))
            weights["model"]["coordinate_grid"] = grid
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_last(ckpt, model=model, config=cfg, payload=weights, restore_rng=False)
            coord_hash = hashlib.sha256(grid.numpy().astype("<f4").tobytes()).hexdigest()
            weights["gate_semantics"][""]["coordinates"]["sha256"] = coord_hash
            load_last(ckpt, model=model, config=cfg, payload=weights, restore_rng=False)
            torch.testing.assert_close(model.coordinate_grid, grid, atol=0, rtol=0)
            self.assertEqual(model.semantic_spec()["coordinates"]["sha256"], coord_hash)

            # Changing inputs in-place must invalidate the checkpoint identity.
            np.save(folder / airfoil_data.FILES["X"], np.zeros((6, 4, 4), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "fingerprints"):
                evaluate_run(config_path, out, checkpoint=ckpt)
