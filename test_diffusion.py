"""Regression tests for diffusion loss and model loading."""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from DiffusionFreeGuidence.DiffusionCondition import mmd_fn
from DiffusionFreeGuidence.TrainCondition import _build_model, sample


class DiffusionTests(unittest.TestCase):
    def test_mmd_matches_original_value_and_gradient(self):
        real = torch.tensor([[0.0], [0.1], [0.3]])
        fake = torch.tensor([[0.2], [0.7]], requires_grad=True)
        rr = (-torch.cdist(real, real).square()).exp().sum() - 3
        rf = (-torch.cdist(real, fake).square()).exp().sum()
        ff = (-torch.cdist(fake, fake).square()).exp().sum() - 2
        expected = -((1 / 6) * rr - (2 / 6) * rf + (1 / 2) * ff).abs().log()
        actual = mmd_fn(real, fake)
        self.assertTrue(torch.equal(actual, expected))
        grad = torch.autograd.grad
        self.assertTrue(torch.equal(grad(actual, fake)[0], grad(expected, fake)[0]))

    def test_mmd_does_not_underflow_on_distant_pairs(self):
        real = torch.tensor([[0.0], [20.0]])
        fake = torch.tensor([[60.0], [80.0]], requires_grad=True)
        loss = mmd_fn(real, fake)
        # Each within-set kernel is exp(-400). Cross terms are below exp(-1599).
        self.assertAlmostEqual(loss.item(), 400 - math.log(2), places=4)
        self.assertTrue(torch.autograd.grad(loss, fake)[0].isfinite().all())

    def test_sampling_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            config = SimpleNamespace(
                device="cpu", model_name="DiffUnet", input_size=14, window_size=48,
                model_path=Path(directory) / "checkpoint.pth",
                syndata_path=Path(directory) / "syn_data" / "windows.npz",
                T=2, w=0.2, sample_type="ddpm", schedule_name="linear",
            )
            torch.save(_build_model(config).state_dict(), config.model_path)
            labels = torch.tensor([[12.0], [80.0]])
            windows = sample(config, labels)
            self.assertEqual(windows.shape, (2, 48, 14))
            with np.load(config.syndata_path) as saved:
                np.testing.assert_array_equal(saved["label"], labels.numpy())
                np.testing.assert_array_equal(saved["data"], windows.numpy())


if __name__ == "__main__":
    unittest.main()
