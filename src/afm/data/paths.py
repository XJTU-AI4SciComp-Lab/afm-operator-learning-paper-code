"""Data addresses are relative to the repository or absolute on this machine."""

from __future__ import annotations

import os
from pathlib import Path, PureWindowsPath


def resolve_data_path(path: str | Path, *, repo_root: Path) -> Path:
    """Resolve an input file independently of the process working directory.

    Data may live outside the repository, including via ``..`` or a symlink.
    This helper does not change the separate restrictions on output paths.
    """
    value = str(path)
    if not value.strip():
        raise ValueError("data path must not be empty")
    candidate = Path(value).expanduser()
    windows = PureWindowsPath(value)
    if os.name != "nt" and windows.drive:
        raise ValueError(f"use a path on this device, not a Windows drive/UNC path: {path}")
    if os.name == "nt" and (windows.drive or windows.root) and not candidate.is_absolute():
        raise ValueError(f"data path must be fully absolute or repository-relative: {path}")
    return (candidate if candidate.is_absolute() else Path(repo_root) / candidate).resolve()


def data_path_label(path: str | Path, *, repo_root: Path) -> str:
    """Keep portable labels inside the repo and real absolute labels outside."""
    resolved = resolve_data_path(path, repo_root=repo_root)
    try:
        return resolved.relative_to(Path(repo_root).resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()
