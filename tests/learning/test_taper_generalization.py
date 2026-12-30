import unittest
from importlib import import_module

import numpy as np
import pandas as pd

experiment = import_module("experiments.27_taper_generalization.experiment")


class TaperGeneralizationTests(unittest.TestCase):
    def test_only_test_lengths_receive_midpoints(self):
        grid = experiment.designs()
        seen = grid[grid.taper == "seen"]
        pd.testing.assert_frame_equal(
            seen.drop(columns="taper"), experiment.base.designs()
        )
        train = np.sort(grid[grid.split == "training"].height_ratio.unique())
        unseen = grid[grid.taper == "unseen"]
        self.assertEqual(set(unseen.split), {"familiar", "longer"})
        self.assertEqual(len(unseen), 266)
        self.assertFalse(grid.duplicated(experiment.base.FEATURES).any())
        for _, group in unseen.groupby("length_m"):
            np.testing.assert_allclose(group.height_ratio, (train[1:] + train[:-1]) / 2)

    def test_reconstruction_enforces_cubic_length_scaling(self):
        grid = experiment.designs()
        grid[experiment.TARGET] = experiment.scale(grid) / (2 + grid.height_ratio)
        test = grid[grid.taper == "unseen"]
        prediction = experiment.network_prediction(
            grid[grid.split == "training"],
            grid[grid.split == "validation"],
            test,
            reduced=True,
            seed=0,
            epochs=1,
        )
        normalized = prediction[experiment.TARGET] / experiment.scale(test)
        self.assertTrue((normalized > 0).all())
        self.assertLess(normalized.groupby(test.height_ratio).std().max(), 1e-12)
        self.assertAlmostEqual(experiment.SCALE, 10 / (70e9 * 0.02**4 / 12))

    def test_scores_keep_all_four_test_groups_and_restore_units(self):
        grid = experiment.designs()
        # A known power law gives the regression a zero-error reference.
        grid[experiment.TARGET] = experiment.scale(grid) / grid.height_ratio
        scores, by_length, factors, _ = experiment.evaluate(
            grid, epochs=1, seeds=(0, 1)
        )
        ratios = np.sort(grid.loc[grid.taper == "unseen", "height_ratio"].unique())
        np.testing.assert_allclose(factors.index, ratios)
        np.testing.assert_allclose(factors.regression, 1 / ratios)
        self.assertEqual(list(factors), ["regression", "seed 0", "seed 1"])
        self.assertEqual(len(by_length), 2 * 14 * 6)
        self.assertEqual(set(by_length.taper), {"seen", "unseen"})
        counts = {
            ("familiar", "seen"): 80,
            ("familiar", "unseen"): 76,
            ("longer", "seen"): 200,
            ("longer", "unseen"): 190,
        }
        for key, group in scores.groupby(["lengths", "taper"]):
            self.assertTrue((group.n == counts[key]).all())
            self.assertEqual(
                group.model.value_counts().to_dict(),
                {
                    "log-linear": 1,
                    "taper-log-linear": 1,
                    "original": 2,
                    "taper-only": 2,
                },
            )
        self.assertEqual(len(scores), 24)
        np.testing.assert_allclose(
            scores.loc[scores.model.str.endswith("log-linear"), "MAE_mm"], 0, atol=1e-10
        )
        reduced = scores[scores.model == "taper-only"]
        for _, group in reduced.groupby(["taper", "seed"]):
            np.testing.assert_allclose(group.MAPE_pct, group.MAPE_pct.iloc[0])

    def test_theoretical_taper_factor_is_independent_of_length(self):
        self.assertAlmostEqual(experiment.theoretical_g(1.0, 0.30), 1 / 3)
        for ratio in (0.25, 0.5, 0.75):
            self.assertAlmostEqual(
                experiment.theoretical_g(ratio, 0.30),
                experiment.theoretical_g(ratio, 0.79),
            )
