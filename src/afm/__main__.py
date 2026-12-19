"""Run the AFM benchmarks and additional paper experiments."""

import argparse
from pathlib import Path

from .summary import TASKS, print_summary
from .experiments import TABLES, print_table, run_variants


def main(argv=None):
    parser = argparse.ArgumentParser(prog="afm", description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action, description in (("train", "Train on one benchmark."),
                                ("evaluate", "Evaluate a final checkpoint.")):
        sub = actions.add_parser(action, help=description)
        sub.add_argument("task", choices=TASKS)
        sub.add_argument("--variant", nargs="+", metavar="NAME",
                         help="Additional experiments in experiments/README.md. Omit for Table 2.")
        sub.add_argument("--seed", type=int, help="Run one seed (default: all configured seeds).")
        if action == "train":
            sub.add_argument("--resume", action="store_true", help="Continue training from saved checkpoints.")
        if action == "evaluate":
            sub.add_argument("--checkpoint", type=Path, help="Read weights from this file; requires --seed.")
            sub.add_argument("--device", help="Evaluation device, e.g. cpu or cuda:0.")
    summary = actions.add_parser("summary", help="Report three-seed errors in paper units.")
    summary.add_argument("task", nargs="?", choices=TASKS, help="Default: all five tasks.")
    summary.add_argument("--reference", action="store_true", help="Summarize the archived seed means.")
    summary.add_argument("--table", choices=TABLES, help="Additional results (single = Table 2 footnote).")
    args = parser.parse_args(argv)
    if args.action == "summary":
        if args.table:
            print_table(args.table, args.task, reference=args.reference)
        else:
            print_summary(args.task, reference=args.reference)
        return 0

    if args.variant:
        return run_variants(args, parser)
    options = ["--config", f"configs/{args.task}.yaml"]
    if args.seed is not None:
        if not 0 <= args.seed < 2**32:
            parser.error("--seed must be between 0 and 4294967295")
        options += ["--seed", str(args.seed)]
    if args.action == "train" and args.resume:
        options.append("--resume")
    if args.action == "evaluate":
        if args.checkpoint:
            if args.seed is None:
                parser.error("--checkpoint requires --seed")
            options += ["--checkpoint", str(args.checkpoint)]
        if args.device:
            options += ["--device", args.device]

    if args.task == "navier_stokes":
        from .ns.__main__ import main as ns_main

        return ns_main([args.action, *options])
    if args.action == "train":
        from .cli.train import main as train_main

        return train_main(options)
    from .cli.evaluate import main as evaluate_main

    return evaluate_main(options)


if __name__ == "__main__":
    raise SystemExit(main())
