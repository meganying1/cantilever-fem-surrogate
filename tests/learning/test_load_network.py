import unittest
from importlib import import_module
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from beam_design.dataset import (
    FEATURE_COLUMNS,
    add_distributed_loads,
    sample_uniform_rectangles,
)

experiment = import_module("experiments.20_load_network.experiment")


class LoadNetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = add_distributed_loads(sample_uniform_rectangles(32))
        cls.validation = add_distributed_loads(sample_uniform_rectangles(8, seed=1))

    def test_compare_same_beams_at_both_training_budgets(self):
        with patch.object(experiment.nn, "fit", wraps=experiment.nn.fit) as fit:
            errors = experiment.evaluate(
                self.training, self.validation, depths=(2,), seeds=(0,), epochs=2
            )
        self.assertEqual(len(errors), 6)
        self.assertTrue(np.isfinite(errors[experiment.METRICS]).all().all())
        self.assertEqual(errors.groupby(["Model", "Load"]).size().tolist(), [1] * 6)
        self.assertEqual(
            [call.kwargs["epochs"] for call in fit.call_args_list], [2, 2, 2]
        )
        for call, flags in zip(fit.call_args_list, [{0}, {1}, {0, 1}], strict=True):
            _, train, valid = call.args
            self.assertEqual(set(train.is_distributed), flags)
            self.assertEqual(set(valid.is_distributed), flags)
            self.assertEqual(len(valid), 8 * len(flags))
            columns = (
                FEATURE_COLUMNS
                if len(flags) == 1
                else [*FEATURE_COLUMNS, "is_distributed"]
            )
            self.assertEqual(call.kwargs["feature_columns"], columns)

    def test_midpoint_and_final_scores_match_independent_training(self):
        errors = experiment.evaluate(
            self.training, self.validation, depths=(1,), seeds=(7,), epochs=4
        )
        columns = [*FEATURE_COLUMNS, "is_distributed"]
        for name, epochs in (("Shared, equal updates", 2), ("Shared, equal epochs", 4)):
            torch.manual_seed(7)
            fitted = experiment.nn.fit(
                experiment.nn.NeuralNetwork(6, 2, (32,)),
                self.training,
                self.validation,
                epochs=epochs,
                batch_size=32,
                learning_rate=0.001,
                feature_columns=columns,
            )
            predictions = experiment.nn.predict(self.validation[columns], fitted)
            for flag, load in enumerate(("Tip", "Uniform")):
                rows = self.validation[self.validation.is_distributed == flag]
                mae = (
                    (predictions.loc[rows.index] - rows[predictions.columns])
                    .abs()
                    .mean()
                )
                expected = [mae.tip_deflection_m * 1000, mae.peak_stress_pa / 1e6]
                actual = errors.loc[
                    (errors.Model == name) & (errors.Load == load), experiment.METRICS
                ]
                np.testing.assert_allclose(actual.iloc[0], expected)

    def test_learning_curves_use_shared_scales_and_epoch_end_weights(self):
        history = []
        with patch.object(
            experiment.nn, "predict", wraps=experiment.nn.predict
        ) as predict:
            experiment.evaluate(
                self.training,
                self.validation,
                depths=(3,),
                seeds=(0,),
                epochs=2,
                history=history,
            )
        self.assertEqual(len(history), 8)
        fitted = predict.call_args.args[1]
        targets = fitted.target_stds.index
        self.assertEqual(len(fitted.validation_losses), 2)
        for epoch in (1, 2):
            valid = [
                mse
                for _, step, _, split, mse in history
                if step == epoch and split == "Validation"
            ]
            self.assertAlmostEqual(
                np.mean(valid), fitted.validation_losses[epoch - 1], places=5
            )
        for split, data in (
            ("Training", self.training),
            ("Validation", self.validation),
        ):
            pred = experiment.nn.predict(data[fitted.feature_means.index], fitted)
            scales = self.training[targets].std(ddof=0)
            squared = ((pred - data[targets]) / scales) ** 2
            for flag, load in enumerate(experiment.LOADS):
                expected = squared[data.is_distributed == flag].to_numpy().mean()
                actual = [
                    mse
                    for _, step, name, group, mse in history
                    if (step, name, group) == (2, load, split)
                ]
                np.testing.assert_allclose(actual, [expected])

    def test_rejects_leakage_and_incomplete_pairs(self):
        for invalid in (self.training, self.validation.iloc[1:]):
            with self.assertRaises(ValueError):
                experiment.evaluate(self.training, invalid)

    def test_rejects_unequal_update_counts(self):
        small = add_distributed_loads(sample_uniform_rectangles(12))
        with self.assertRaisesRegex(ValueError, "update count"):
            experiment.evaluate(small, self.validation)

    def test_paired_differences_match_seeds_after_shuffling(self):
        errors = pd.DataFrame(
            [
                (1, 0, "Tip", experiment.SEPARATE, 1, 5),
                (1, 1, "Tip", experiment.SHARED_EQUAL_UPDATES, 7, 8),
                (1, 0, "Tip", experiment.SHARED_EQUAL_EPOCHS, 0.5, 4),
                (1, 1, "Tip", experiment.SEPARATE, 6, 10),
                (1, 1, "Tip", experiment.SHARED_EQUAL_EPOCHS, 4, 13),
                (1, 0, "Tip", experiment.SHARED_EQUAL_UPDATES, 3, 6),
            ],
            columns=["Depth", "Seed", "Load", "Model", *experiment.METRICS],
        )
        delta = experiment.paired_differences(errors, seeds=(0, 1))
        np.testing.assert_allclose(
            delta[experiment.SHARED_EQUAL_UPDATES], [[2, 1], [1, -2]]
        )
        np.testing.assert_allclose(
            delta[experiment.SHARED_EQUAL_EPOCHS], [[-0.5, -1], [-2, 3]]
        )
        with self.assertRaisesRegex(ValueError, "all three"):
            experiment.paired_differences(errors.iloc[1:], seeds=(0, 1))

    def test_rejects_missing_seed_even_when_all_three_scores_are_absent(self):
        index = pd.MultiIndex.from_product(
            [
                [1],
                ["Tip", "Uniform"],
                [0, 1],
                [
                    experiment.SEPARATE,
                    experiment.SHARED_EQUAL_UPDATES,
                    experiment.SHARED_EQUAL_EPOCHS,
                ],
            ],
            names=["Depth", "Load", "Seed", "Model"],
        )
        errors = index.to_frame(index=False)
        errors[experiment.METRICS] = 1.0
        incomplete = errors[(errors.Load == "Tip") | (errors.Seed == 0)]
        with self.assertRaisesRegex(ValueError, r"Uniform.*Missing \[1\]"):
            experiment.paired_differences(incomplete, seeds=(0, 1))
