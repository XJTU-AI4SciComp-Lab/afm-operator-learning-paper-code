"""Validate the final-checkpoint metric and Burgers forecast interval."""

from . import nonnegative_int, positive_int


def validate_evaluation_config(config):
    settings = config.get("evaluation", {})
    if settings.get("checkpoint", "last.pt") != "last.pt":
        raise ValueError("The reported experiments evaluate the final checkpoint")
    if settings.get("metrics", ["relative_l2"]) != ["relative_l2"]:
        raise ValueError("evaluation.metrics must be [relative_l2]")
    if config["task"] == "darcy":
        return []
    if config["task"] != "burgers":
        raise ValueError(f"Unsupported task: {config['task']}")
    frames = positive_int(config["data"]["frames"], "data.frames")
    test = config["time"]["test"]
    start = nonnegative_int(test["initial_frame_zero_based"], "initial_frame_zero_based")
    steps = positive_int(test["rollout_steps"], "rollout_steps")
    if test.get("mode") != "autoregressive" or start + steps >= frames:
        raise ValueError("Burgers requires a valid autoregressive forecast interval")
    return [("autoregressive", start, steps)]
