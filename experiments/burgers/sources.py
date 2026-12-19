"""Validate user-supplied upstream files before parsing or executing definitions."""
import hashlib
import json
import os
from pathlib import Path


SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text(encoding="utf-8"))
EXTERNAL = {entry["local_file"]: entry["sha256"] for spec in SOURCES.values()
            for entry in spec["originals"] if "local_file" in entry}
BUNDLED = [name for name, spec in SOURCES.items() if spec.get("license_file")]


def verified_bytes(name):
    expected = EXTERNAL[name]
    root = os.environ.get("AFM_BURGERS_SOURCES")
    if not root:
        raise ValueError(f"Provide --sources DIR with {name}. See sources.json.")
    path = Path(root)
    if path.is_file():
        locations = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(locations, dict) or name not in locations:
            raise ValueError(f"Missing {name} in {path}")
        source = path.parent / locations[name]
    else:
        source = path / name
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {name}. Use the original bytes listed in sources.json.")
    return content


def basis_bytes():
    spec = SOURCES["hpm"]["basis"]
    content = (Path(__file__).parent / spec["file"]).read_bytes()
    if hashlib.sha256(content).hexdigest() != spec["sha256"]:
        raise ValueError("Frozen HPM basis SHA-256 mismatch")
    return content


def check_sources(models):
    if "hpm" in models:
        basis_bytes()
    for name in EXTERNAL:
        if name.partition("/")[0] in models:
            verified_bytes(name)
