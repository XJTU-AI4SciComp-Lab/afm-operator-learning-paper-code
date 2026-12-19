"""Additional paper experiments. Keep the Table 2 reference runs unique."""

import csv
import json
import math
import statistics
import sys

from . import summary as main
from .summary import FINAL_EPOCH, SEEDS, _check_fields, _check_steps, _valid_error


NS = "navier_stokes"
GATES = ("symmetric", "fixed_rff", "nogate", "reciprocal_exp_tanh", "reciprocal_exp", "direct")
EXPERTS = ("experts_1", "experts_2", "main", "experts_8", "experts_16")
TRANSFER = ("transfer_fno", "transfer_afm")
TABLES = {
    "3": (("darcy", NS), ("main", *GATES)),
    "4": (("darcy",), EXPERTS),
    "5": ((NS,), TRANSFER),
    "single": ((NS,), ("single_frame",)),
}


def _metrics(variant):
    if variant in TRANSFER:
        return ("native32", "direct64", "interpolation64")
    return ("single_frame",) if variant == "single_frame" else ("relative_l2",)


def _seeds(task, variant):
    # The third Darcy run of the unbounded variant was never started.
    return SEEDS[:2] if (task, variant) == ("darcy", "reciprocal_exp") else SEEDS


def run_variants(args, parser):
    from . import ablations, transfer

    allowed = list(ablations.variants_for(args.task)) if args.task in ("darcy", NS) else []
    if args.task == NS:
        allowed.extend((*TRANSFER, "single_frame"))
    if getattr(args, "checkpoint", None):
        parser.error("Additional variants read their own last.pt. Omit --checkpoint.")
    if any(v not in allowed for v in args.variant):
        parser.error(f"Additional variants for {args.task}: {', '.join(allowed) or 'none'}")
    if len(set(args.variant)) != len(args.variant):
        parser.error("Pass each variant once.")
    if args.seed is not None and any(args.seed not in _seeds(args.task, v) for v in args.variant):
        parser.error("Use a paper seed (42/43/44, except Darcy reciprocal_exp: 42/43).")
    options = dict(resume=getattr(args, "resume", False), evaluate=args.action == "evaluate",
                   device=getattr(args, "device", None) or "auto")
    failed = False
    for v in args.variant:
        for seed in _seeds(args.task, v) if args.seed is None else (args.seed,):
            print(f"{args.action} {args.task} {v} seed={seed}", flush=True)
            try:
                if v in TRANSFER or v == "single_frame":
                    transfer.run(v, seed, **options)
                else:
                    ablations.run(args.task, v, seed, **options)
            except FloatingPointError as exc:
                if v != "reciprocal_exp":
                    raise
                print(f"Non-finite {args.task} {v} seed={seed}: {exc}", file=sys.stderr)
                failed = True
    return int(failed)


def _reference():
    # No second full-model record is accepted for either ablation table.
    data = {(t, "main", s, "relative_l2"): x for (t, s), x in main.main_reference().items()}
    expected = {(t, v, s, m) for tasks, variants in TABLES.values() for t in tasks
                for v in variants if v != "main" for s in SEEDS for m in _metrics(v)}
    with (main.ROOT / "results" / "experiments.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            t, v, s = row["task"], row["variant"], int(row["seed"])
            key = t, v, s, row["metric"]
            if key not in expected:
                raise ValueError(f"Unexpected or duplicate experiment: {key}")
            expected.remove(key)
            status = row["status"]
            if status == "ok" and s in _seeds(t, v):
                value = float(row["relative_l2"])
                if not _valid_error(value):
                    raise ValueError(f"Invalid error for {key}")
                data[key] = value
            elif (v == "reciprocal_exp" and not row["relative_l2"] and
                  status in (("not_started",) if s not in _seeds(t, v)
                             else ("nonfinite_training", "nonfinite_evaluation"))):
                data[key] = status
            else:
                raise ValueError(f"Invalid status for {key}")
    if expected:
        raise ValueError(f"Missing reference rows: {sorted(expected)}")
    return data


def _single_input(directory, variant, seed):
    path = directory / "metrics.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    _check_fields(path, record, variant=variant, seed=seed, epoch=FINAL_EPOCH, test_samples=200,
                  test_start=1000, initial_frame=10, forecast_steps=10)
    scores = record["scores"]
    columns = _metrics(variant)
    if set(scores) != set(columns):
        raise ValueError(f"Wrong evaluation modes in {path}")
    with (directory / "per_sample.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["sample_id", *columns]:
            raise ValueError(f"Unexpected sample columns in {directory}")
        rows = list(reader)
    if [int(row["sample_id"]) for row in rows] != list(range(1000, 1200)):
        raise ValueError(f"Invalid test sample indices in {directory}")
    for name, score in scores.items():
        _check_steps(path, record["per_step"][name], 10)
        values = [float(r[name]) for r in rows]
        if not (_valid_error(score) and all(map(_valid_error, values))
                and math.isclose(statistics.fmean(values), score)):
            raise ValueError(f"Inconsistent {name} scores in {directory}")
    return scores


def _local(task, variant, seed):
    directory = main.ROOT / "outputs" / "experiments" / task / variant / f"seed_{seed}"
    if variant in TRANSFER or variant == "single_frame":
        return _single_input(directory, variant, seed)
    if seed not in _seeds(task, variant):
        return {"relative_l2": "not_started"}
    path = directory / "failure.json"
    if variant != "main" and path.is_file():
        record = json.loads(path.read_text(encoding="utf-8"))
        _check_fields(path, record, task=task, variant=variant, seed=seed, non_finite=True)
        if variant != "reciprocal_exp" or record["phase"] not in ("training", "evaluation"):
            raise ValueError(f"Unresolved failure in {path}")
        return {"relative_l2": "nonfinite_" + record["phase"]}
    value = main._read_result(task, seed, variant)
    if not _valid_error(value):
        raise ValueError(f"Invalid relative L2: {task} {variant} {seed}")
    return {"relative_l2": value}


def print_table(table, task=None, *, reference=False):
    tasks, variants = TABLES[table]
    if task and task not in tasks:
        raise SystemExit(f"Expected a task in {tasks} for this table.")
    records = _reference() if reference else {}
    scale, digits = (1, 6) if table == "5" else (1000, 3)
    print(f"{'Paper' if reference else 'Local'} relative L2 (x{scale}), mean +/- sample SD")
    for t in (task,) if task else tasks:
        for v in variants:
            if not reference:
                for s in SEEDS:
                    for m, x in _local(t, v, s).items():
                        records[t, v, s, m] = x
            for m in _metrics(v):
                results = {s: records[t, v, s, m] for s in SEEDS}
                values = [x * scale for x in results.values() if _valid_error(x)]
                issues = [f"{s}={x}" for s, x in results.items() if isinstance(x, str)]
                score = f"{statistics.mean(values):.{digits}f}" if values else "---"
                if len(values) > 1:
                    score += f" +/- {statistics.stdev(values):.{digits}f}"
                if issues:
                    score += f" ({len(values)} finite, {', '.join(issues)})"
                label = "experts_4 (main)" if table == "4" and v == "main" else v
                if table == "5":
                    label += "/" + m
                print(f"{t:16} {label:29} {score}")
