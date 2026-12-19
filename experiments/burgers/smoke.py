"""One small optimizer update per model, without generating experiment results."""
import csv
import math

import torch

from .data import Normalization
from .models import build
from .protocol import ROOT, load_config
from .training import build_optimizer, parameter_count, seed_everything, update_batch


def smoke(names, device):
    config = load_config()
    with (ROOT / "reference.csv").open(encoding="utf-8", newline="") as handle:
        counts = {r["model"]: int(r["trainable_real_parameters"]) for r in csv.DictReader(handle)}
    if torch.device(device).type == "cpu":
        torch.set_num_threads(1)
    x = (4 * torch.arange(256) + 0.5) / 1024
    trajectory = torch.stack([(2 * torch.pi * (x - shift)).sin()
                              for shift in (0, .05, .10)])[None, :, :, None].to(device)
    for name in names:
        seed_everything()
        model = build(name, x).to(device)
        if parameter_count(model) != counts[name]:
            raise ValueError(f"{name} parameter count differs from the paper run")
        optimizer, scheduler = build_optimizer(model, config["training"], 282)
        loss, norm = update_batch(model, trajectory, Normalization(0, 1), optimizer, scheduler,
                                  config["execution"])
        if scheduler.last_epoch != 1 or not math.isfinite(loss) or not math.isfinite(norm):
            raise RuntimeError(f"{name} failed its optimizer update")
        print(f"{name}  {counts[name]:,} parameters  synthetic update OK", flush=True)
        del optimizer, scheduler, model
