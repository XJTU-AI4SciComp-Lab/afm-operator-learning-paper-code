"""Prepare the two downsampled benchmarks or verify any AFM dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.io import loadmat

from afm.data.fingerprints import matches_arrays


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("darcy", "burgers", "navier_stokes", "airfoil", "pipe")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path: Path, spec: dict) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See DATA.md for the upstream file and placement.")
    if file_sha256(path) == spec["sha256"]:
        return "file SHA-256"
    if spec.get("arrays") and matches_arrays(path, spec):
        return "field and coordinate SHA-256"
    raise ValueError(f"{path} differs from the paper data. Check the source file, sampling and order.")


def prepare_darcy(source: Path, out: Path, count: int) -> None:
    # Loading one MATLAB variable at a time bounds memory for the 421 x 421 fields.
    tensors = {}
    for key, name in (("x", "coeff"), ("y", "sol")):
        values = loadmat(source, variable_names=[name])[name]
        if values.shape != (1024, 421, 421):
            raise ValueError(f"{source}: unexpected {name} shape {values.shape}")
        retained = np.ascontiguousarray(values[:count, ::5, ::5], dtype=np.float32)
        tensors[key] = torch.from_numpy(retained)
        del values
    torch.save(tensors, out)


def prepare_burgers(source: Path, out: Path) -> None:
    with h5py.File(source, "r") as raw, h5py.File(out, "w") as prepared:
        values = raw["tensor"]
        if values.shape != (10000, 201, 1024):
            raise ValueError(f"{source}: unexpected tensor shape {values.shape}")
        # PDEBench supplies one more time coordinate than recorded states.
        x = raw["x-coordinate"][:]
        t = raw["t-coordinate"][:]
        if x.shape != (1024,) or t.shape not in ((201,), (202,)):
            raise ValueError(f"{source}: unexpected coordinate dimensions {x.shape}, {t.shape}")
        prepared.create_dataset("x-coordinate", data=x[::4], dtype="float32")
        prepared.create_dataset("t-coordinate", data=t[:201:5], dtype="float32")
        trajectory = prepared.create_dataset("tensor", (10000, 41, 256), dtype="float32")
        # Sequential reads avoid point-by-point HDF5 selection over compressed data.
        for first in range(0, len(values), 16):
            trajectory[first:first + 16] = values[first:first + 16][:, ::5, ::4]
        prepared.attrs["source_shape"] = values.shape
        prepared.attrs["time_stride"] = 5
        prepared.attrs["space_stride"] = 4
        prepared.attrs["sampling"] = "tensor[:, ::time_stride, ::space_stride]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    check = sub.add_parser("verify", help="verify the prepared data for one task or all tasks")
    check.add_argument("task", choices=(*TASKS, "all"))
    for task in ("darcy", "burgers"):
        convert = sub.add_parser(task, help=f"prepare {task} from its original downloaded file(s)")
        convert.add_argument("--raw-dir", required=True, type=Path, help="directory containing original files")
    for command in sub.choices.values():
        command.add_argument("--data-dir", type=Path, default=ROOT / "data", help="data directory (default: project data/)")
    args = parser.parse_args()
    task = args.task if args.action == "verify" else args.action
    manifest = json.loads((ROOT / "data_manifest.json").read_text(encoding="utf-8"))
    for spec in manifest["sources"]:
        if task != "all" and spec["task"] != task:
            continue
        target = args.data_dir / Path(spec["path"]).relative_to("data")
        if args.action != "verify" and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            # Publish only a complete file with the expected tensor fingerprints.
            with tempfile.NamedTemporaryFile(dir=target.parent, suffix=target.suffix, delete=False) as stream:
                tmp = Path(stream.name)
            try:
                if task == "darcy":
                    train = spec["name"] == "darcy"
                    name = f"piececonst_r421_N1024_smooth{1 if train else 2}.mat"
                    prepare_darcy(args.raw_dir / name, tmp, 1024 if train else 200)
                else:
                    prepare_burgers(args.raw_dir / "1D_Burgers_Sols_Nu0.001.hdf5", tmp)
                method = verify(tmp, spec)
                os.replace(tmp, target)
            finally:
                tmp.unlink(missing_ok=True)
        else:
            method = verify(target, spec)
        print(f"OK  {target} ({method})")


if __name__ == "__main__":
    main()
