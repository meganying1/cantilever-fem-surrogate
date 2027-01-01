import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from beam_design.dataset import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    add_distributed_loads,
    sample_uniform_rectangles,
)
from beam_design.ml import neural_network
from beam_design.ml.neural_network import NeuralNetwork, fit, predict


class NeuralNetworkTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.training = sample_uniform_rectangles(10)
        self.validation = sample_uniform_rectangles(4, seed=1)
        self.features = self.validation[FEATURE_COLUMNS]
        self.model = NeuralNetwork(5, 2, (8, 4))

    def train(self):
        return fit(
            self.model,
            self.training,
            self.validation,
            epochs=2,
            batch_size=4,
            learning_rate=0.001,
        )

    def fit_with_losses(self, losses, *, patience=None, min_delta=0.0):
        validation = iter(losses)
        batch_loss = neural_network._batch_loss
        snapshots = {}

        def controlled_loss(model, features, targets):
            if model.training:
                return batch_loss(model, features, targets)
            return torch.tensor(next(validation), dtype=torch.float64)

        def capture(epoch, fitted):
            snapshots[epoch] = predict(self.features, fitted)

        with patch.object(neural_network, "_batch_loss", controlled_loss):
            fitted = fit(
                self.model,
                self.training,
                self.validation,
                epochs=len(losses),
                # Keep validation in one batch so each epoch consumes one scripted loss.
                batch_size=len(self.training),
                learning_rate=0.001,
                patience=patience,
                min_delta=min_delta,
                on_epoch_end=capture,
            )
        return fitted, snapshots

    def test_patience_resets_and_restores_best_epoch(self):
        losses = [0.50, 0.45, 0.46, 0.47, 0.44, 0.45, 0.46, 0.48, 0.40]
        fitted, snapshots = self.fit_with_losses(losses, patience=3)
        self.assertEqual(fitted.best_epoch, 5)
        self.assertEqual(fitted.validation_losses, losses[:8])
        self.assertEqual(len(fitted.training_losses), 8)
        self.assertEqual(list(snapshots), list(range(1, 9)))
        self.assertFalse(snapshots[5].equals(snapshots[8]))
        pd.testing.assert_frame_equal(predict(self.features, fitted), snapshots[5])

    def test_min_delta_is_strict_but_small_improvements_are_saved(self):
        fitted, snapshots = self.fit_with_losses(
            [1.0, 0.9375, 0.875, 0.5], patience=2, min_delta=0.125
        )
        self.assertEqual(fitted.best_epoch, 3)
        self.assertEqual(len(snapshots), 3)
        pd.testing.assert_frame_equal(predict(self.features, fitted), snapshots[3])

    def test_restore_best_at_epoch_limit(self):
        fitted, snapshots = self.fit_with_losses([0.4, 0.4, 0.5], patience=4)
        self.assertEqual(fitted.best_epoch, 1)
        pd.testing.assert_frame_equal(predict(self.features, fitted), snapshots[1])

    def test_default_keeps_last_epoch(self):
        fitted, snapshots = self.fit_with_losses([0.4, 0.5, 0.6])
        self.assertIsNone(fitted.best_epoch)
        pd.testing.assert_frame_equal(predict(self.features, fitted), snapshots[3])

    def test_architecture(self):
        self.assertEqual(self.model(torch.zeros(3, 5)).shape, (3, 2))
        self.assertEqual(
            sum(p.numel() for p in self.model.parameters()), 6 * 8 + 9 * 4 + 5 * 2
        )

    def test_training_statistics_and_epoch_losses(self):
        fitted = self.train()
        self.assertEqual(len(fitted.training_losses), 2)
        self.assertEqual(len(fitted.validation_losses), 2)
        self.assertTrue(
            np.isfinite(fitted.training_losses + fitted.validation_losses).all()
        )
        for columns, means, scales in (
            (FEATURE_COLUMNS, fitted.feature_means, fitted.feature_stds),
            (TARGET_COLUMNS, fitted.target_means, fitted.target_stds),
        ):
            pd.testing.assert_series_equal(means, self.training[columns].mean())
            pd.testing.assert_series_equal(scales, self.training[columns].std(ddof=0))
        residual = predict(self.features, fitted) - self.validation[TARGET_COLUMNS]
        expected = np.mean((residual.to_numpy() / fitted.target_stds.to_numpy()) ** 2)
        np.testing.assert_allclose(fitted.validation_losses[-1], expected, rtol=1e-5)

    def test_output_units_and_row_index(self):
        fitted = self.train()
        with torch.no_grad():
            output = self.model.linear_relu_stack[-1]
            assert isinstance(output, torch.nn.Linear)
            assert output.bias is not None
            output.weight.zero_()
            output.bias.copy_(torch.tensor([1.0, -1.0]))
        features = self.features.iloc[::-1]
        result = predict(features, fitted)
        self.assertTrue(result.index.equals(features.index))
        self.assertEqual(list(result.columns), TARGET_COLUMNS)
        expected = fitted.target_means + fitted.target_stds * [1, -1]
        np.testing.assert_allclose(result, np.tile(expected, (len(features), 1)))

    def test_feature_order_does_not_change_predictions(self):
        fitted = self.train()
        pd.testing.assert_frame_equal(
            predict(self.features, fitted), predict(self.features.iloc[:, ::-1], fitted)
        )

    def test_missing_extra_and_duplicate_columns(self):
        fitted = self.train()
        for invalid in (
            self.features.drop(columns="length_m"),
            self.features.assign(extra=1),
            self.features[[*FEATURE_COLUMNS, "force_n"]],
        ):
            with (
                self.subTest(columns=invalid.columns.tolist()),
                self.assertRaises(ValueError),
            ):
                predict(invalid, fitted)

    def test_constant_columns_rejected_and_small_variation_allowed(self):
        self.training["inertia_m4"] *= 1e-8
        self.validation["inertia_m4"] *= 1e-8
        self.train()
        for column, value in (
            ("force_n", 1.0),
            ("peak_stress_pa", 1.0),
            ("length_m", 0.3),
        ):
            original = self.training.copy()
            self.training[column] = value
            with (
                self.subTest(column=column, value=value),
                self.assertRaisesRegex(ValueError, column),
            ):
                self.train()
            self.training = original

    def test_nonfinite_inputs(self):
        fitted = self.train()
        with self.assertRaisesRegex(ValueError, "finite"):
            predict(self.features.assign(force_n=np.inf), fitted)
        self.validation.loc[0, "tip_deflection_m"] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            self.train()

    def test_wrong_network_dimensions(self):
        for width in (0, -4):
            with self.subTest(width=width), self.assertRaises(ValueError):
                NeuralNetwork(5, 2, (width,))
        for inputs, outputs, message in ((4, 2, "input size"), (5, 1, "output size")):
            self.model = NeuralNetwork(inputs, outputs, (8,))
            with (
                self.subTest(inputs=inputs),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.train()

    def test_output_broadcasting_is_rejected(self):
        class WrongShape(NeuralNetwork):
            def forward(self, features):
                return super().forward(features)[:, :1]

        self.model = WrongShape(5, 2, (8,))
        with self.assertRaisesRegex(ValueError, "identical shapes"):
            self.train()

    def test_invalid_training_settings(self):
        for name, value in (
            ("patience", 0),
            ("patience", -1),
            ("min_delta", -0.1),
            ("min_delta", float("inf")),
            ("min_delta", float("nan")),
            ("epochs", 0),
            ("epochs", -1),
            ("batch_size", 0),
            ("learning_rate", float("nan")),
        ):
            settings = {"epochs": 1, "batch_size": 4, "learning_rate": 0.001}
            settings[name] = value
            with (
                self.subTest(name=name, value=value),
                self.assertRaisesRegex(ValueError, name),
            ):
                fit(self.model, self.training, self.validation, **settings)  # ty: ignore[invalid-argument-type]

    def test_mixed_loads_require_explicit_features(self):
        self.training = add_distributed_loads(self.training)
        self.validation = add_distributed_loads(self.validation)
        with self.assertRaisesRegex(ValueError, "feature_columns"):
            self.train()
        for columns in (FEATURE_COLUMNS, [*FEATURE_COLUMNS, "is_distributed"]):
            fitted = fit(
                NeuralNetwork(len(columns), 1, (8,)),
                self.training,
                self.validation,
                epochs=1,
                batch_size=4,
                learning_rate=0.001,
                feature_columns=columns,
                target_columns=["peak_stress_pa"],
            )
            self.assertEqual(list(fitted.feature_means.index), columns)
            result = predict(self.validation[columns], fitted)
            self.assertEqual(list(result.columns), ["peak_stress_pa"])
