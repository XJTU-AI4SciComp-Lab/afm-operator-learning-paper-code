"""Physical-space, forty-step autonomous evaluation of the final checkpoint."""
from __future__ import annotations
import csv
import time
import numpy as np
import torch
from .protocol import inside_output, sha256, write_json


@torch.no_grad()
def rollout(model, physical_trajectory, normalization):
    model.eval()
    state = normalization.encode(physical_trajectory[:, 0])
    predictions = []
    for _ in range(physical_trajectory.shape[1] - 1):
        state = model(state)
        if state.shape != physical_trajectory[:, 0].shape or not torch.isfinite(state).all():
            raise FloatingPointError("Invalid or non-finite autonomous prediction")
        predictions.append(normalization.decode(state))
    return torch.stack(predictions, dim=1)


def relative_metrics(prediction, target):
    p = np.asarray(prediction, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.shape != t.shape or p.ndim != 4 or not np.isfinite(p).all() or not np.isfinite(t).all():
        raise ValueError("Metric inputs must be finite matching [B,T,N,1]")
    error = np.sum((p - t) ** 2, axis=(2, 3))
    reference = np.sum(t ** 2, axis=(2, 3))
    per_step = np.sqrt(error) / np.maximum(np.sqrt(reference), 1e-12)
    per_trajectory = np.sqrt(error.sum(1)) / np.maximum(np.sqrt(reference.sum(1)), 1e-12)
    return per_trajectory, per_step


def evaluate_model(model, loader, normalization, directory, device, metadata):
    directory = inside_output(directory)
    directory.mkdir(parents=True, exist_ok=True)
    count = len(loader.dataset)
    predictions_file = directory / "predictions.npy"
    prediction_array = None
    trajectory_errors, step_errors, indices = [], [], []
    offset = 0
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for batch in loader:
        truth = batch["trajectory"].to(device)
        prediction = rollout(model, truth, normalization).cpu().numpy()
        target = truth[:, 1:].cpu().numpy()
        values, steps = relative_metrics(prediction, target)
        if prediction_array is None:
            prediction_array = np.lib.format.open_memmap(predictions_file, mode="w+", dtype=np.float32,
                                                         shape=(count,) + prediction.shape[1:])
        prediction_array[offset:offset + len(prediction)] = prediction
        offset += len(prediction)
        trajectory_errors.extend(values.tolist())
        step_errors.extend(steps.tolist())
        indices.extend(batch["index"].tolist())
    if offset != count or not count or indices != list(range(loader.dataset.start, loader.dataset.stop)):
        raise ValueError(f"Evaluation coverage mismatch: {offset}/{count}")
    prediction_array.flush()
    del prediction_array
    elapsed = time.perf_counter() - start
    array = np.asarray(trajectory_errors)
    step_array = np.asarray(step_errors)
    with (directory / "per_trajectory.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_index", "relative_l2", "final_step_relative_l2"])
        writer.writerows(zip(indices, trajectory_errors, step_array[:, -1]))
    with (directory / "per_step.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["forecast_step", "relative_l2"])
        writer.writerows(enumerate(step_array.mean(0), 1))
    np.save(directory / "per_sample_per_step.npy", step_array)
    summary = dict(metadata, completed=True, test_count=count,
        relative_l2=float(array.mean()), relative_l2_median=float(np.median(array)),
        relative_l2_p90=float(np.quantile(array, .9)), final_step_relative_l2=float(step_array[:, -1].mean()),
        per_step_relative_l2=step_array.mean(0).tolist(),
        metric="mean_of_per_sample_space_time_relative_l2", across_seed_std=None,
        evaluation_seconds=elapsed, evaluation_peak_allocated_bytes=(torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None),
        required_files=["predictions.npy", "per_trajectory.csv", "per_step.csv", "per_sample_per_step.npy"])
    summary["artifact_sha256"] = {filename: sha256(directory / filename) for filename in summary["required_files"]}
    write_json(directory / "metrics.json", summary)
    return summary
