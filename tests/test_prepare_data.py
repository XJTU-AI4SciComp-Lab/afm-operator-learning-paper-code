"""Check archive-independent dataset verification, including physical coordinates."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch

from afm.data.fingerprints import matches_arrays
from afm.data.loaders import resolve_data_splits
from afm.data.provenance import collect_data_manifest


def field(array):
    buffer = np.ascontiguousarray(array, dtype="<f4")
    return {"shape": list(array.shape), "dtype": "float32",
            "sha256": hashlib.sha256(buffer).hexdigest()}


class PreparedDataTests(unittest.TestCase):
    def test_burgers_coordinate_changes_are_detected(self):
        arrays = {
            "tensor": np.arange(12, dtype=np.float32).reshape(2, 2, 3),
            "x-coordinate": np.array([0.1, 0.4, 0.7], dtype=np.float32),
            "t-coordinate": np.array([0.0, 0.05], dtype=np.float32),
        }
        spec = {"task": "burgers", "arrays": {k: field(v) for k, v in arrays.items()}}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.hdf5"
            with h5py.File(path, "w") as data:
                for key, value in arrays.items():
                    data.create_dataset(key, data=value, compression="gzip")
            self.assertTrue(matches_arrays(path, spec))
            with h5py.File(path, "r+") as data:
                data["x-coordinate"][0] = 0
            self.assertFalse(matches_arrays(path, spec))

    def test_darcy_dtype_and_sample_order_are_checked(self):
        x = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
        spec = {"task": "darcy", "arrays": {"x": field(x), "y": field(x)}}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fields.pt"
            for y, expected in ((x, True), (x[::-1].copy(), False), (x.astype("float64"), False)):
                torch.save({"x": torch.from_numpy(x), "y": torch.from_numpy(y)}, path)
                self.assertEqual(matches_arrays(path, spec), expected)


class DarcySplitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        sources = []
        for name, ids in (("darcy", [0, 1]), ("darcy_test", [2, 3])):
            path = self.root / f"{name}.pt"
            fields = self.save(path.name, ids)
            sources.append({"name": name, "task": "darcy", "path": path.name,
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "arrays": {k: field(v.numpy()) for k, v in fields.items()}})
            # Preserve the tensors while changing both archive encoding and location.
            torch.save(fields, self.root / f"moved_{name}.pt", _use_new_zipfile_serialization=False)
        (self.root / "data_manifest.json").write_text(json.dumps({"sources": sources}), encoding="utf-8")

    def save(self, name, ids):
        x = torch.tensor(ids, dtype=torch.float32).view(-1, 1, 1).repeat(1, 2, 2)
        fields = {"x": x, "y": 10 + x}
        torch.save(fields, self.root / name)
        return fields

    def check_sources(self, valid, **paths):
        config = {"task": "darcy", "data": {"train_samples": 2, "test_samples": 2, **paths}}
        for check in (collect_data_manifest, resolve_data_splits):
            with self.subTest(check=check.__name__, **paths):
                if valid:
                    check(config, repo_root=self.root)
                else:
                    with self.assertRaises(ValueError):
                        check(config, repo_root=self.root)

    def test_relocated_and_repacked_files_keep_their_roles(self):
        self.save("custom.pt", [4, 5])
        self.check_sources(True, train_file="moved_darcy.pt", test_file="moved_darcy_test.pt")
        self.check_sources(False, train_file="custom.pt", test_file="moved_darcy.pt")
        self.check_sources(False, train_file="moved_darcy_test.pt", test_file="custom.pt")

    def test_external_pairs_must_not_share_samples(self):
        self.save("train.pt", [4, 5])
        (self.root / "copy.pt").write_bytes((self.root / "train.pt").read_bytes())
        self.save("reversed.pt", [5, 4])
        self.save("partial.pt", [6, 4])
        for name in ("copy.pt", "reversed.pt", "partial.pt"):
            self.check_sources(False, train_file="train.pt", test_file=name)
        self.save("test.pt", [6, 7])
        self.check_sources(True, train_file="train.pt", test_file="test.pt")

    def test_single_file_uses_disjoint_ranges(self):
        self.save("all.pt", [4, 5, 6, 7])
        self.check_sources(True, file="all.pt")
