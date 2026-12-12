"""Locate evaluation results for an external checkpoint."""

from pathlib import Path

from afm.data.provenance import sha256_file


def external_checkpoint_output(output_root: Path, task: str, seed: int, checkpoint: Path) -> tuple[Path, str]:
    digest = sha256_file(checkpoint)
    directory = output_root / "checkpoint_evaluations" / task / f"seed_{seed}" / digest
    return directory, digest
