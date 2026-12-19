"""Report all configured models, including failed, incomplete and missing runs."""
import csv
from .protocol import (MODEL_NAMES, compatible_sources, inside_output, read_json, run_directory,
                       sha256, source_manifest, suite_directory, write_json)


def collect(config):
    rows = []
    current_sources = source_manifest()
    for name in MODEL_NAMES:
        directory = run_directory(config, name)
        status = read_json(directory / "status.json")
        metrics = read_json(directory / "evaluation/metrics.json")
        training = read_json(directory / "training_summary.json")
        manifest = read_json(directory / "manifest.json")
        state = status.get("status", "missing")
        valid = state == "complete" and metrics.get("completed") is True
        checkpoint = directory / "last.pt"
        if valid:
            valid = (metrics.get("model") == name and metrics.get("seed") == 42
                     and training.get("global_step") == 141000
                     and len(metrics.get("per_step_relative_l2", [])) == 40)
            valid = valid and checkpoint.is_file() and metrics.get("checkpoint_sha256") == sha256(checkpoint)
            valid = valid and metrics.get("epoch") == 500 and metrics.get("test_count") == 1000
            valid = valid and metrics.get("signature") == status.get("signature") == training.get("signature")
            valid = valid and compatible_sources(manifest.get("source_hashes"), current_sources)
            required = metrics.get("required_files", [])
            valid = valid and bool(required)
            for filename in required:
                path = (directory / "evaluation" / filename).resolve()
                try:
                    path.relative_to((directory / "evaluation").resolve())
                    valid = valid and path.is_file()
                    if valid:
                        valid = metrics.get("artifact_sha256", {}).get(filename) == sha256(path)
                except ValueError:
                    valid = False
        if state == "complete" and not valid:
            state = "invalid_artifacts"
        rows.append({"model": name, "seed": 42, "status": state,
            "relative_l2": metrics.get("relative_l2") if valid else None,
            "relative_l2_x1000": metrics["relative_l2"] * 1000 if valid else None,
            "final_step_relative_l2": metrics.get("final_step_relative_l2") if valid else None,
            "trainable_real_parameters": training.get("trainable_real_parameters"),
            "training_seconds": training.get("training_seconds"),
            "training_peak_allocated_bytes": training.get("training_peak_allocated_bytes"),
            "across_seed_std": None, "error": status.get("error")})
    directory = suite_directory(config)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(directory / "summary.json", {"seed": 42, "models": rows,
        "scope": "fixed AFM training protocol; single seed; original architectural defaults, not per-model optimal tuning"})
    return rows
