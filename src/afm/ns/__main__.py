"""Train AFM or evaluate a final checkpoint on the ten-frame Navier–Stokes benchmark."""

import argparse
import os
from contextlib import contextmanager

import torch

from afm.evaluation.outputs import external_checkpoint_output

from .data import load_config, load_data, project_path
from .experiment import evaluate, train


@contextmanager
def run_lock(directory):
    """OS-held lock released on process exit, including after interruption."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ".run.lock"
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"Another process is using {directory.name}") from exc
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another process is using {directory.name}") from exc
        yield


def select_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Choose cpu, cuda, cuda:N, or auto.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this Python environment.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {device.index} is unavailable.")
    return device


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "evaluate"):
        sub = commands.add_parser(command)
        sub.add_argument("--config", default="configs/navier_stokes.yaml")
        sub.add_argument("--seed", type=int, help="Default: run all configured seeds.")
        sub.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
        sub.add_argument("--output", help="Output root containing one directory per seed.")
        if command == "train":
            sub.add_argument("--resume", action="store_true", help="Resume the seed's last.pt.")
        else:
            sub.add_argument("--checkpoint", help="Score an existing checkpoint. Requires --seed.")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    if args.command == "evaluate" and args.checkpoint and args.seed is None:
        parser.error("--checkpoint requires --seed")
    seeds = config["seeds"] if args.seed is None else [args.seed]
    output = project_path(args.output or config["output_root"])
    device = select_device(args.device)
    train_data, test_data, normalizer = load_data(config)
    for seed in seeds:
        directory = output / f"seed_{seed}"
        checkpoint = directory / "last.pt"
        digest = None
        if args.command == "evaluate" and args.checkpoint:
            checkpoint = project_path(args.checkpoint)
            if checkpoint != (directory / "last.pt").resolve():
                base = output if args.output else output.parent
                directory, digest = external_checkpoint_output(base, config["task"], seed, checkpoint)
        with run_lock(directory):
            if args.command == "train":
                resume = args.resume and (args.seed is not None or (directory / "last.pt").is_file())
                train(config, seed, device, directory, train_data, test_data, normalizer, resume=resume)
            else:
                evaluate(config, seed, device, directory, test_data,
                         checkpoint=checkpoint, checkpoint_sha256=digest)
                print(directory / "metrics.json")


if __name__ == "__main__":
    main()
