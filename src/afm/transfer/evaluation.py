"""Frame 10 → 11–20, using only predicted fields after the initial frame."""

import csv
import io

import torch

from afm.ns.experiment import _json, _text, trajectory_errors
from .models import evaluation_models, periodic_bilinear


def fourier_errors(prediction, target):
    """Table 5 uses Parseval's identity, with multiplicities for the omitted half."""
    p = torch.fft.rfft2(prediction.double(), norm="forward")
    t = torch.fft.rfft2(target.double(), norm="forward")
    weights = t.real.new_full((t.shape[-1],), 2)
    weights[0] = weights[-1] = 1
    error = ((p - t).abs().square() * weights).sum((-2, -1))
    truth = (t.abs().square() * weights).sum((-2, -1)).clamp_min(1e-24)
    return (error.sum(1) / truth.sum(1)).sqrt(), (error / truth).sqrt()


def forecast(model, initial, normalizer):
    state = normalizer.encode_input(initial)
    frames = []
    for _ in range(10):
        state = model(state)
        frames.append(normalizer.decode_target(state))
    return torch.stack(frames, 1)


@torch.inference_mode()
def score(model, test, normalizer, config, device):
    """Return joint and per-frame spatial errors, retaining one row per trajectory."""
    native, fine = evaluation_models(model, config["variant"])
    rows = {}
    for batch in test.split(config["eval_batch_size"]):
        initial, truth = batch[:, 9], batch[:, 10:]
        if fine is None:
            # Match the single-frame evaluation's encode/decode round trip.
            prediction = forecast(native, initial.to(device), normalizer)
            target = normalizer.decode_target(normalizer.encode_target(truth).to(device))
            errors = {"single_frame": trajectory_errors(prediction, target)}
        else:
            coarse = forecast(native, initial[:, ::2, ::2].contiguous().to(device), normalizer).cpu()
            direct = forecast(fine, initial.to(device), normalizer).cpu()
            errors = {
                "native32": fourier_errors(coarse, truth[..., ::2, ::2]),
                "direct64": fourier_errors(direct, truth),
                "interpolation64": fourier_errors(periodic_bilinear(coarse), truth),
            }
        for name, (joint, frames) in errors.items():
            row = torch.cat((joint[:, None], frames), dim=1).cpu()
            if not torch.isfinite(row).all():
                raise FloatingPointError(f"Non-finite forecast error in {name}")
            rows.setdefault(name, []).append(row)
    return {key: torch.cat(value).double() for key, value in rows.items()}


def report(directory, config, seed, errors):
    start = config["data"]["train_samples"]
    count = config["data"]["test_samples"]
    if any(values.shape != (count, 11) for values in errors.values()):
        raise ValueError("Expected ten forecasts for each test trajectory")
    result = {
        "variant": config["variant"], "seed": seed, "epoch": config["training"]["epochs"],
        "test_samples": count, "test_start": start, "initial_frame": 10, "forecast_steps": 10,
        "scores": {name: values[:, 0].mean().item() for name, values in errors.items()},
        "per_step": {name: values[:, 1:].mean(0).tolist() for name, values in errors.items()},
    }
    table = io.StringIO(newline="")
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["sample_id", *errors])
    writer.writerows(zip(range(start, start + count), *(v[:, 0].tolist() for v in errors.values())))
    _text(directory / "per_sample.csv", table.getvalue())
    _json(directory / "metrics.json", result)
    print(f"{config['variant']} seed {seed}  {result['scores']}", flush=True)
    return result
