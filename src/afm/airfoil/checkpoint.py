"""Airfoil checkpoint identity, reusing the existing atomic serializer."""
from __future__ import annotations

import copy

from afm.training.checkpoint import load_last, save_last
from .data import manifest_identity


def check_data_identity(payload, manifest):
    expected = payload.get("config", {}).get("airfoil_data_identity")
    if expected is None or expected != manifest_identity(manifest):
        raise ValueError("Airfoil checkpoint data fingerprints, split indices or target channel do not match")


def restore(path, *, model, config, payload, device="cpu", restore_rng=False):
    return load_last(path, model=model, config=config, payload=payload, device=device, restore_rng=restore_rng)


def save(path, *, manifest, **kwargs):
    config = copy.deepcopy(kwargs.pop("config"))
    config["airfoil_data_identity"] = manifest_identity(manifest)
    save_last(path, config=config, **kwargs)
