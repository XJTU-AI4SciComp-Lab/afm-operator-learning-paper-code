"""Derive Tables 3 and 4 from the two main experiment configurations."""

import copy


GATE_AND_SPECTRAL = ("symmetric", "fixed_rff", "nogate", "reciprocal_exp_tanh", "reciprocal_exp", "direct")
EXPERT_COUNTS = {f"experts_{n}": n for n in (1, 2, 8, 16)}


def variants_for(task):
    """The independent four-expert model uses the existing main runs."""
    if task == "darcy":
        return GATE_AND_SPECTRAL + tuple(EXPERT_COUNTS)
    if task == "navier_stokes":
        return GATE_AND_SPECTRAL
    raise ValueError(f"No gate or spectral ablations for {task!r}")


def derive_config(base, variant):
    """Keep the main model as the initialization template for each replacement."""
    config = copy.deepcopy(base)
    if variant not in variants_for(config["task"]):
        raise ValueError(f"Unknown {config['task']} ablation {variant!r}")
    model = config["model"]
    if (model["gate"] != {"type": "tanh", "init": "random", "relation": "independent"}
            or model["kernel"] != {"type": "multi_expert", "count": 4, "strength": 10}
            or model.get("prenorm", False) is not False):
        raise ValueError("Start from the main AFM gates, four experts and disabled prenorm")
    config["run_name"] = variant
    config["output_root"] = "outputs/experiments"
    config["ablation"] = {"version": 1, "variant": variant}
    if variant in EXPERT_COUNTS:
        model["kernel"]["count"] = EXPERT_COUNTS[variant]
    elif variant == "symmetric":
        model["gate"]["relation"] = "symmetric"
    elif variant == "fixed_rff":
        config["ablation"]["fixed_rff"] = {"features": model["channels"], "feature_seed": 0, "sigma": 1.0}
    return config
