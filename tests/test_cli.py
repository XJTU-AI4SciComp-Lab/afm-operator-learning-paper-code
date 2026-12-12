"""Check resume and seed selection through the public training command."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import call, patch

from afm.__main__ import main
from afm.cli import train
from afm.ns import __main__ as ns


class CommandTests(unittest.TestCase):

    def test_reference_summary_reports_all_paper_tasks(self):
        output = io.StringIO()
        with redirect_stdout(output):
            main(["summary", "--reference"])
        tasks = [line.split()[0] for line in output.getvalue().splitlines()[1:]]
        self.assertEqual(tasks, ["darcy", "airfoil", "pipe", "navier_stokes", "burgers"])

    def test_resume_selects_the_checkpoint_for_each_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            config = {"task": "burgers", "run_name": "main", "seeds": [42, 43]}
            checkpoint = root / "outputs/burgers/main/seed_42/last.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
            config_path = root / "configs/burgers.yaml"
            with (
                patch.object(train, "ROOT", root),
                patch.object(train, "_load_yaml", return_value=config),
                patch.object(train, "run") as run,
            ):
                main(["train", "burgers", "--resume"])
                self.assertEqual(run.call_args_list, [
                    call(config_path, seeds=[42], resume=checkpoint),
                    call(config_path, seeds=[43], resume=None),
                ])
                main(["train", "burgers", "--seed", "7", "--resume"])
                run.assert_called_with(config_path, seeds=[7], resume=root / "outputs/burgers/main/seed_7/last.pt")

    def test_ns_accepts_a_seed_outside_the_default_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cfg = {"seeds": [42, 43, 44], "output_root": str(root)}
            with (
                patch.object(ns, "load_config", return_value=cfg),
                patch.object(ns, "load_data", return_value=(1, 2, 3)),
                patch.object(ns, "select_device", return_value="cpu"),
                patch.object(ns, "train") as run,
            ):
                main(["train", "navier_stokes", "--seed", "7", "--resume"])
            run.assert_called_once_with(cfg, 7, "cpu", root / "seed_7", 1, 2, 3, resume=True)
