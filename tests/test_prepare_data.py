"""Check archive-independent dataset verification, including physical coordinates."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch

from afm.data.fingerprints import matches_arrays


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
