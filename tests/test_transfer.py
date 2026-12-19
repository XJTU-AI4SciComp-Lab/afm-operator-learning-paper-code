"""Small CPU tests for the single-frame NS and resolution-transfer protocols."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from afm import transfer
from afm.data.normalization import fit_temporal_normalization
from afm.transfer.evaluation import fourier_errors, score
from afm.transfer.models import evaluation_models, periodic_bilinear


def small_config(variant):
    cfg = transfer.configuration(variant)
    cfg["model"].update(channels=2, depth=1)
    cfg["data"].update(train_samples=4, test_samples=2)
    cfg["training"].update(batch_size=2, epochs=2)
    return cfg


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, previous)

    def test_paper_settings(self):
        for variant in transfer.VARIANTS:
            cfg = transfer.configuration(variant)
            model = cfg["model"]
            self.assertEqual((model["channels"], model["depth"], model["input_channels"]), (48, 8, 1))
            self.assertEqual(model["prenorm"], variant == "single_frame")
            self.assertEqual(model["spatial_shape"], [64, 64] if variant == "single_frame" else [32, 32])
            self.assertEqual(cfg["training"]["window_chunk_size"], 128)
        fno = transfer.configuration("transfer_fno")["model"]
        self.assertEqual((fno["modes"], fno["projection_channels"]), (12, 128))

    @torch.inference_mode()
    def test_zero_added_modes_and_periodic_nodes(self):
        model = transfer.build_operator(small_config("transfer_afm"), 42, "cpu")
        native, direct = evaluation_models(model, "transfer_afm")
        data = torch.randn(2, 32, 32)
        torch.testing.assert_close(model(data), native(data), atol=0, rtol=0)
        bank = model.blocks[0].spectral
        kernel = direct.blocks[0].spectral.kernel
        self.assertEqual(torch.count_nonzero(kernel[..., 17:48, :]).item(), 0)
        self.assertEqual(torch.count_nonzero(kernel[..., 17:]).item(), 0)
        self.assertTrue(torch.equal(kernel[..., :16, :17], bank._kernel()[..., :16, :]))
        self.assertTrue(torch.equal(kernel[..., -16:, :17], bank._kernel()[..., -16:, :]))
        q = torch.tensor([[1, j / 16] for j in range(17)])
        phase = 2 * torch.pi * (q @ bank.rff_B.T)
        expected = bank.mix_features(torch.cat([phase.sin(), phase.cos()], 1))
        torch.testing.assert_close(kernel[..., 16, :17].permute(2, 0, 1), expected)
        expanded = periodic_bilinear(data)
        self.assertTrue(torch.equal(data, expanded[:, ::2, ::2]))
        torch.testing.assert_close(expanded[:, -1, 0], (data[:, -1, 0] + data[:, 0, 0]) * 0.5)

    def test_parseval_and_from_frame10(self):
        target = torch.rand(2, 10, 64, 64, dtype=torch.double)
        pred = torch.randn_like(target)
        joint, steps = fourier_errors(pred, target)
        for dims, actual in [((1, 2, 3), joint), ((2, 3), steps)]:
            expected = torch.linalg.vector_norm(pred - target, dim=dims) / torch.linalg.vector_norm(target, dim=dims)
            torch.testing.assert_close(actual, expected)
        cfg = small_config("transfer_fno")
        trajectories = torch.arange(1, 21).float().view(1, 20, 1, 1).expand(1, 20, 64, 64)
        normalizer = fit_temporal_normalization(trajectories)
        errors = score(torch.nn.Identity(), trajectories, normalizer, cfg, "cpu")
        expected = torch.arange(1, 11).double() / torch.arange(11, 21)
        for result in errors.values():
            torch.testing.assert_close(result[0, 1:], expected, atol=1e-6, rtol=1e-6)

    def test_resume_and_final_evaluation(self):
        train = torch.randn(4, 20, 64, 64)
        test = torch.randn(2, 20, 64, 64)
        data = train, test, fit_temporal_normalization(train)
        for variant in transfer.VARIANTS:
            cfg = small_config(variant)
            with self.subTest(variant=variant), TemporaryDirectory() as tmp, \
                    patch.object(transfer, "configuration", return_value=cfg), \
                    patch.object(transfer, "load_data", return_value=data):
                work = Path(tmp)
                with patch.object(transfer, "OUTPUT", work / "continuous"):
                    expected = transfer.run(variant, 42, device="cpu")
                with patch.object(transfer, "OUTPUT", work / "restart"):
                    folder = transfer.OUTPUT / variant / "seed_42"
                    with self.assertRaises(FileNotFoundError):
                        transfer.run(variant, 42, evaluate=True, device="cpu")
                    # Interrupt just after the first complete, atomic checkpoint.
                    write = transfer._atomic

                    def interrupt(path, save):
                        write(path, save)
                        raise InterruptedError()

                    with patch.object(transfer, "_atomic", side_effect=interrupt), self.assertRaises(InterruptedError):
                        transfer.run(variant, 42, resume=True, device="cpu")
                    with self.assertRaisesRegex(ValueError, "final epoch"):
                        transfer.run(variant, 42, evaluate=True, device="cpu")
                    actual = transfer.run(variant, 42, resume=True, device="cpu")
                    self.assertEqual(actual, expected)
                    self.assertEqual(transfer.run(variant, 42, evaluate=True, device="cpu"), expected)
                    self.assertEqual(json.loads((folder / "metrics.json").read_text()), expected)
                    with (folder / "per_sample.csv").open(newline="") as handle:
                        rows = list(csv.DictReader(handle))
                    self.assertEqual([r["sample_id"] for r in rows], ["4", "5"])
                    for key, value in expected["scores"].items():
                        self.assertAlmostEqual(value, sum(float(r[key]) for r in rows) / 2)
