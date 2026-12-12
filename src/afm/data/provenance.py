"""Fingerprint the actual configured files without assuming their location."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .paths import data_path_label, resolve_data_path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reference_sources(repo_root: Path) -> list[dict[str, Any]]:
    manifest = repo_root / "data_manifest.json"
    if not manifest.is_file():
        return []
    return json.loads(manifest.read_text(encoding="utf-8")).get("sources", [])


def inspect_data_source(
    path: Path, *, repo_root: Path, references: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Exact reference paths are strict; relocated copies match by content.

    A newly supplied file can be structurally valid without having a known
    reference hash. Mark that distinction explicitly rather than rejecting an
    external address or claiming to have verified its benchmark identity.
    """
    path = resolve_data_path(path, repo_root=repo_root)
    actual = sha256_file(path)
    references = list(references)
    exact = []
    for item in references:
        try:
            reference = resolve_data_path(item["path"], repo_root=repo_root)
        except ValueError:  # A manifest copied from a different operating system.
            continue
        if reference == path:
            exact.append(item)
    matched = exact or [item for item in references if item.get("sha256") == actual]
    expected = {item.get("sha256") for item in matched}
    verification = "unverified"
    if matched:
        verification = "verified" if expected == {actual} else "mismatch"
    match = "path" if exact else ("sha256" if matched else None)
    if exact and verification == "mismatch":
        from .fingerprints import matches_arrays

        if any(item.get("arrays") and matches_arrays(path, item) for item in exact):
            verification = "verified"
            match = "array_sha256"
    result = {
        "path": data_path_label(path, repo_root=repo_root),
        "sha256": actual,
        "bytes": path.stat().st_size,
        "verification": verification,
        "match": match,
        "reference_paths": [str(item["path"]) for item in matched],
    }
    if matched:
        result["expected_sha256"] = sorted(str(value) for value in expected)
    return result


def collect_data_manifest(config: Mapping[str, Any], *, repo_root: Path) -> dict[str, Any]:
    from .loaders import resolve_data_paths

    _, paths = resolve_data_paths(config, repo_root=repo_root)
    references = reference_sources(repo_root)
    sources = []
    for path in dict.fromkeys(paths.values()):
        item = inspect_data_source(path, repo_root=repo_root, references=references)
        if item["verification"] == "mismatch":
            raise ValueError(f"Data fingerprint mismatch for {path}")
        item["splits"] = [split for split, source in paths.items() if source == path]
        sources.append(item)
    return {"schema_version": 1, "scope": "configured_data_files", "sources": sources}
