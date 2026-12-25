import unittest
from importlib import import_module

import numpy as np
import pandas as pd

from beam_design.dataset import add_distributed_loads, sample_uniform_rectangles

experiment = import_module("experiments.19_load_regression.experiment")


class LoadRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = add_distributed_loads(sample_uniform_rectangles(40))
        cls.validation = add_distributed_loads(sample_uniform_rectangles(12, seed=1))

    def test_shuffled_pairs_give_the_same_scores(self):
        errors, checks, _ = experiment.evaluate(self.training, self.validation)
        shuffled = self.validation.sample(frac=1, random_state=4).reset_index(drop=True)
        other_errors, other_checks, _ = experiment.evaluate(self.training, shuffled)
        pd.testing.assert_frame_equal(errors, other_errors)
        pd.testing.assert_frame_equal(checks, other_checks)

    def test_rejects_missing_duplicate_and_leaked_pairs(self):
        for invalid in (
            self.validation.iloc[1:],
            pd.concat([self.validation] * 2, ignore_index=True),
            self.training,
        ):
            with self.assertRaises(ValueError):
                experiment.evaluate(self.training, invalid)

    def test_indicator_changes_what_the_models_can_distinguish(self):
        errors, checks, weights = experiment.evaluate(self.training, self.validation)
        self.assertEqual(len(errors), 12)
        self.assertTrue((checks.loc[~checks.Flag, "Tied (%)"] == 100).all())
        self.assertTrue((checks.loc[checks.Flag, "Tip > uniform (%)"] == 100).all())
        np.testing.assert_allclose(
            np.exp(weights["Log", True].loc[experiment.FLAG]), [3 / 8, 1 / 2]
        )
        exact = errors[(errors.Model == "Log") & errors.Flag]
        np.testing.assert_allclose(exact.iloc[:, 3:], 0, atol=1e-9)

    def test_unflagged_gap_error_equals_mean_analytical_change(self):
        _, checks, _ = experiment.evaluate(self.training, self.validation)
        tip = self.validation[self.validation.is_distributed == 0]
        expected = [
            tip.tip_deflection_m.mean() * 5 / 8 * 1e3,
            tip.peak_stress_pa.mean() / 2 * 1e-6,
        ]
        for model in ("Raw", "Log"):
            rows = checks[(checks.Model == model) & ~checks.Flag]
            np.testing.assert_allclose(rows["Gap MAE (mm or MPa)"], expected)
