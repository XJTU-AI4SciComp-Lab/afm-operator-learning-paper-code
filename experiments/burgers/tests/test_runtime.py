import ast
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import uuid

import h5py
import numpy as np
import torch
from torch import nn

from .. import protocol, worker
from ..protocol import ROOT, load_config, read_json, run_directory, sha256


class TinyFixture(nn.Module):
    """Test only: a cheap stochastic model exercises the full resume controller."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(1, 4), nn.Tanh(), nn.Dropout(.1), nn.Linear(4, 1))
    def forward(self, value):
        return self.layers(value)


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_standalone_plan_from_unrelated_cwd(self):
        result = subprocess.run([sys.executable, "-B", str(ROOT / "run.py"), "--plan"],
                                cwd=ROOT.parent, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        planned = json.loads(result.stdout)
        self.assertEqual(len(planned["runs"]), 14)
        self.assertTrue(planned["read_only"])

    def test_runtime_adapters_do_not_import_external_project_packages(self):
        for file in (ROOT / "models").rglob("*.py"):
            if file.name.startswith("test_"):
                continue
            tree = ast.parse(file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level == 0:
                    self.assertNotIn((node.module or "").split(".")[0], {"ahpm", "rsno", "ablation"}, str(file))
                elif isinstance(node, ast.Import):
                    for name in node.names:
                        self.assertNotIn(name.name.split(".")[0], {"ahpm", "rsno", "ablation"}, str(file))

    def test_epoch_resume_exact_and_evaluation_preserves_training_metadata(self):
        token = uuid.uuid4().hex[:12]
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        patched = patch.object(protocol, "OUTPUT_ROOT", root)
        patched.start()
        self.addCleanup(patched.stop)
        base = root / f"unit_fixture_{token}"
        base.mkdir(parents=True)
        file = base / "data.hdf5"
        rng = np.random.default_rng(7)
        with h5py.File(file, "w") as handle:
            handle["tensor"] = rng.normal(1, .2, (4, 3, 256)).astype(np.float32)
            handle["x-coordinate"] = ((np.arange(256) * 4 + .5) / 1024).astype(np.float32)
            handle["t-coordinate"] = np.arange(3, dtype=np.float32) * .05
        config = load_config()
        config["models"] = ["fno"]
        config["data"].update(file=str(file), train_samples=3, test_samples=1, frames=3)
        config["training"].update(epochs=2, batch_size=2)
        config["evaluation"].update(rollout_steps=2, batch_size=1)
        config["execution"].update(device="cpu", pair_chunk_size=3, activation_checkpointing=True)
        config["run_name"] = f"unit_uninterrupted_{token}"
        factory = lambda name, x: TinyFixture()
        with patch.object(worker, "build", factory):
            worker.execute(config, "fno", _testing=True)
        full_dir = run_directory(config, "fno")
        final = torch.load(full_dir / "last.pt", weights_only=True)
        interrupted = copy.deepcopy(config)
        interrupted["run_name"] = f"unit_resumed_{token}"
        original_save = worker.save_checkpoint
        class SimulatedStop(Exception):
            pass
        def stopping_save(path, state):
            original_save(path, state)
            if state["epoch"] == 1:
                raise SimulatedStop()
        with patch.object(worker, "build", factory), patch.object(worker, "save_checkpoint", stopping_save):
            with self.assertRaises(SimulatedStop):
                worker.execute(interrupted, "fno", _testing=True)
        # A new launch without --pair-chunk must honor the previous run's chunk.
        interrupted["execution"]["pair_chunk_size"] = load_config()["execution"]["pair_chunk_size"]
        with patch.object(worker, "build", factory):
            worker.execute(interrupted, "fno", resume=True, _testing=True)
        resumed_dir = run_directory(interrupted, "fno")
        resumed = torch.load(resumed_dir / "last.pt", weights_only=True)
        self.assertEqual(resumed["execution_history"][-1]["execution"]["pair_chunk_size"], 3)
        for key in final["model_state"]:
            torch.testing.assert_close(final["model_state"][key], resumed["model_state"][key], rtol=0, atol=0)
        self.assertEqual(resumed["global_step"], 4)
        before_manifest = (resumed_dir / "manifest.json").read_bytes()
        before_config = (resumed_dir / "resolved_config.json").read_bytes()
        before_summary = read_json(resumed_dir / "training_summary.json")
        interrupted["execution"]["pair_chunk_size"] = 8
        with patch.object(worker, "build", factory):
            worker.execute(interrupted, "fno", evaluate_only=True, _testing=True)
        self.assertEqual(before_manifest, (resumed_dir / "manifest.json").read_bytes())
        self.assertEqual(before_config, (resumed_dir / "resolved_config.json").read_bytes())
        after = read_json(resumed_dir / "training_summary.json")
        self.assertEqual(before_summary, after)
        # Identity mismatch must reject before overwriting the original records.
        with h5py.File(file, "r+") as handle:
            handle["tensor"][0, 0, 0] += .1
        with patch.object(worker, "build", factory):
            with self.assertRaisesRegex(ValueError, "identity differs"):
                worker.execute(interrupted, "fno", resume=True, _testing=True)
        self.assertEqual(before_manifest, (resumed_dir / "manifest.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
