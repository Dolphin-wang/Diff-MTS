"""Run from the Diff-MTS root with python -m unittest -v test_eva_regressor."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import eva_regressor as regressor


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.model = torch.nn.Identity()

    def test_unequal_batches_are_weighted_by_sample(self):
        batches = [
            (torch.tensor([[13.0], [8.0]]), torch.tensor([[3.0], [8.0]])),
            (torch.tensor([[2.0]]), torch.tensor([[15.0]])),
        ]
        rmse, score = regressor.evaluate(self.model, batches)
        self.assertAlmostEqual(rmse, math.sqrt((10**2 + 13**2) / 3))
        self.assertAlmostEqual(score, 2 * math.expm1(1) / 3)

    def test_perfect_predictions(self):
        data = torch.tensor([[1.0], [2.0]])
        self.assertEqual(regressor.evaluate(self.model, [(data, data)]), (0, 0))

    def test_empty_input(self):
        empty = torch.empty(0, 1)
        for batches in ([], [(empty, empty)]):
            with self.subTest(batches=batches):
                with self.assertRaisesRegex(ValueError, "at least one sample"):
                    regressor.evaluate(self.model, batches)

    def test_mismatched_counts(self):
        with self.assertRaisesRegex(ValueError, "counts must match"):
            regressor.evaluate(self.model, [(torch.ones(2), torch.ones(1))])

    def test_nonfinite_input(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "finite"):
                    regressor.evaluate(
                        self.model, [(torch.tensor([value]), torch.zeros(1))]
                    )


class DatasetTests(unittest.TestCase):
    def test_full_sensor_order(self):
        data = np.arange(1, 22, dtype=np.float32).reshape(1, 1, 21)
        features, labels = regressor._regression_dataset(
            {"data": data, "label": np.array([25])}, "cpu"
        ).tensors
        expected = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]
        self.assertEqual(features[0, 0].tolist(), expected)
        self.assertEqual(labels.shape, (1, 1))
        self.assertEqual(labels.dtype, torch.float32)

    def test_preselected_features(self):
        data = torch.arange(84, dtype=torch.float32).reshape(2, 3, 14)
        labels = torch.tensor([[7.0], [3.0]])
        dataset = regressor._regression_dataset(
            {"data": data, "label": labels}, "cpu"
        )
        self.assertTrue(torch.equal(dataset.tensors[0], data))
        self.assertTrue(torch.equal(dataset.tensors[1], labels))

    def test_invalid_shapes(self):
        for shape in ((2, 14), (2, 4, 20), (0, 4, 14), (2, 0, 14)):
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    regressor._regression_dataset(
                        {"data": torch.ones(shape), "label": [1, 2]}, "cpu"
                    )
        with self.assertRaisesRegex(ValueError, "one target per window"):
            regressor._regression_dataset(
                {"data": torch.ones(2, 3, 14), "label": [1]}, "cpu"
            )

    def test_train_and_validation_only_use_generated_samples(self):
        config = SimpleNamespace(device="cpu")
        generated = {"data": torch.zeros(10, 3, 21), "label": torch.arange(10)}
        original = {"data": torch.ones(2, 3, 14), "label": [100, 101]}
        with patch.object(regressor, "LSTM"), patch.object(
            regressor, "train", return_value=(1.5, 2.5)
        ) as train:
            result = regressor.predictive_score_metrics(config, original, generated)
        self.assertEqual(result, (1.5, 2.5))
        _, _, training, validation, test = train.call_args[0]
        train_ids = set(training.dataset.indices)
        dev_ids = set(validation.dataset.indices)
        self.assertEqual((len(train_ids), len(dev_ids)), (8, 2))
        self.assertFalse(train_ids & dev_ids)
        self.assertEqual(train_ids | dev_ids, set(range(10)))
        self.assertIs(training.dataset.dataset, validation.dataset.dataset)
        self.assertEqual(test.dataset.tensors[1].flatten().tolist(), [100, 101])


if __name__ == "__main__":
    unittest.main()
