"""Check the additional paper commands independently of the training data."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import call, patch

from afm import ablations, experiments, summary, transfer
from afm.__main__ import main


class PaperTests(unittest.TestCase):
    def test_reference_rounding_and_shared_control(self):
        output = io.StringIO()
        with redirect_stdout(output):
            for table in experiments.TABLES:
                main(["summary", "--reference", "--table", table])
        text = output.getvalue()
        self.assertEqual(text.count("3.331 +/- 0.001"), 2)
        for score in ("25.331 +/- 1.275", "15.342 +/- 1.871", "3.396 +/- 0.045",
                      "0.043502 +/- 0.001664", "0.090421 +/- 0.002260",
                      "0.098072 +/- 0.000314", "0.118781 +/- 0.001006",
                      "10.423 (1 finite", "--- (0 finite"):
            self.assertIn(score, text)
        self.assertEqual(set(ablations.variants_for("navier_stokes")), set(experiments.GATES))
        self.assertEqual(set(transfer.VARIANTS), {"single_frame", *experiments.TRANSFER})

    def test_validate_entire_queue_before_starting(self):
        with patch.object(ablations, "run") as run, redirect_stderr(io.StringIO()):
            for variant in ("experts_4", "main", "single_frame", "transfer_afm", "symmetric"):
                with self.subTest(variant=variant), self.assertRaises(SystemExit):
                    main(["train", "darcy", "--variant", "symmetric", variant])
            run.assert_not_called()

    def test_unbounded_failures_are_visible_and_other_seeds_continue(self):
        with (patch.object(ablations, "run", side_effect=FloatingPointError("non-finite")) as run,
              redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO())):
            for task, seeds in (("darcy", (42, 43)), ("navier_stokes", (42, 43, 44))):
                run.reset_mock()
                self.assertEqual(main(["train", task, "--variant", "reciprocal_exp"]), 1)
                self.assertEqual(run.call_args_list, [
                    call(task, "reciprocal_exp", s, device="auto", evaluate=False, resume=False)
                    for s in seeds])

    def test_local_single_input_checks_sample_ids_and_protocol(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(summary, "ROOT", Path(tmp)):
            directory = Path(tmp) / "outputs/experiments/navier_stokes/single_frame/seed_42"
            directory.mkdir(parents=True)
            path = directory / "metrics.json"
            metric = dict(variant="single_frame", seed=42, epoch=500, test_samples=200,
                          test_start=1000, initial_frame=10, forecast_steps=10,
                          scores={"single_frame": 0.1}, per_step={"single_frame": [0.1] * 10})
            path.write_text(json.dumps(metric), encoding="utf-8")
            def read():
                return experiments._local("navier_stokes", "single_frame", 42)
            with (directory / "per_sample.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["sample_id", "single_frame"])
                writer.writerows((i, 0.1) for i in range(1000, 1200))
            self.assertEqual(read(), metric["scores"])
            for changes in ({"epoch": 1}, {"seed": 43}, {"variant": "transfer_afm"},
                            {"initial_frame": 1}, {"scores": {"single_frame": 0.2}}):
                path.write_text(json.dumps(metric | changes), encoding="utf-8")
                with self.assertRaises(ValueError):
                    read()
            path.write_text(json.dumps(metric), encoding="utf-8")
            samples = directory / "per_sample.csv"
            samples.write_text(samples.read_text(encoding="utf-8").replace("1199,", "1198,"), encoding="utf-8")
            with self.assertRaises(ValueError):
                read()

    def test_never_fall_back_to_archived_data_when_local_files_are_missing(self):
        with (tempfile.TemporaryDirectory() as tmp, patch.object(summary, "ROOT", Path(tmp)),
              redirect_stdout(io.StringIO()), self.assertRaises(SystemExit)):
            main(["summary", "--table", "4"])
