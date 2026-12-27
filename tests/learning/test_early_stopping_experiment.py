import unittest
from importlib import import_module
from unittest.mock import patch

import numpy as np
import torch

from beam_design.dataset import add_distributed_loads, sample_uniform_rectangles

experiment = import_module("experiments.21_early_stopping.experiment")


class PatienceExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = add_distributed_loads(sample_uniform_rectangles(32))
        cls.validation = add_distributed_loads(sample_uniform_rectangles(8, seed=1))

    def test_replay_stops_before_later_improvement(self):
        losses = [0.50, 0.45, 0.46, 0.47, 0.44, 0.45, 0.46, 0.48, 0.40]
        replay = experiment.simulate_early_stopping
        self.assertEqual(replay(losses, 3), (8, 5))
        self.assertEqual(replay(losses, 9), (9, 9))
        self.assertEqual(replay([0.5, 0.5, 0.4], 1), (2, 1))
        with self.assertRaises(ValueError):
            replay([], 1)

    def test_replay_matches_live_training(self):
        seed = 2
        losses, checkpoints = experiment.train_seed(
            self.training, self.validation, seed, epochs=12
        )
        minima = {
            i + 1
            for i, loss in enumerate(losses)
            if loss < min(losses[:i], default=np.inf)
        }
        self.assertEqual(set(checkpoints), minima)
        for patience in (1, 3, 12):
            torch.manual_seed(seed)
            fitted = experiment.nn.fit(
                experiment.nn.NeuralNetwork(6, 2, (32, 32, 32)),
                self.training,
                self.validation,
                epochs=12,
                batch_size=32,
                learning_rate=0.001,
                feature_columns=experiment.FEATURES,
                patience=patience,
            )
            stop, best = experiment.simulate_early_stopping(losses, patience)
            self.assertEqual(
                (stop, best), (len(fitted.validation_losses), fitted.best_epoch)
            )
            self.assertEqual(
                checkpoints[best], experiment.validation_mae(self.validation, fitted)
            )

    def test_one_trajectory_per_seed_and_correct_checkpoint_lookup(self):
        losses = [0.5] * 6 + [0.25] * 194
        checkpoints = {1: {"Tip deflection (mm)": 1.0}, 7: {"Tip deflection (mm)": 1.5}}
        with patch.object(
            experiment, "train_seed", return_value=(losses, checkpoints)
        ) as train:
            results, _ = experiment.evaluate(
                self.training, self.validation, seeds=(0, 1)
            )
        self.assertEqual(train.call_count, 2)
        self.assertEqual(len(results), 10)
        self.assertEqual(results.loc[(5, 0), "Missed MSE"], 0.25)
        self.assertEqual(results.loc[(5, 0), "Tip deflection (mm)"], 1.0)
        self.assertEqual(results.loc[(10, 1), "Tip deflection (mm)"], 1.5)
        self.assertEqual(results.loc[(200, 1), "Saved (%)"], 0.0)

    def test_rejects_shared_designs_and_missing_pairs(self):
        for invalid in (self.training, self.validation.iloc[1:]):
            with self.assertRaises(ValueError):
                experiment.evaluate(self.training, invalid)
