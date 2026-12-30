import unittest
from importlib import import_module

import numpy as np

experiment = import_module("experiments.28_taper_loads.experiment")


class TaperLoadTests(unittest.TestCase):
    def test_load_pairs_stay_together_and_test_ratios_are_unseen(self):
        grid = experiment.designs()
        groups = grid.groupby(["length_m", "height_ratio"])
        self.assertTrue((groups.split.nunique() == 1).all())
        self.assertTrue((groups.is_distributed.agg(list).map(tuple) == (0, 1)).all())
        test = grid[grid.split.isin(["familiar", "longer"])]
        self.assertEqual(len(test), 2 * 14 * 19)
        self.assertEqual(test.height_ratio.nunique(), 19)
        self.assertFalse(
            test.height_ratio.isin(grid.loc[grid.taper == "seen", "height_ratio"]).any()
        )
        self.assertTrue((test.taper == "unseen").all())

    def test_uniform_beam_has_equal_total_force_at_both_lengths(self):
        for length in (0.30, 0.79):
            tip, uniform = [experiment.fem_tip(length, 1.0, t, 32) for t in (0, 1)]
            self.assertAlmostEqual(uniform / tip, 3 / 8)

    def test_interaction_recovers_load_dependent_power_law(self):
        data = experiment.designs()
        t = data.is_distributed
        data["g"] = 0.4**t * data.height_ratio ** (-0.7 + 0.2 * t)
        data[experiment.TARGET] = data.g * experiment.previous.scale(data)
        scores, ratios, coefficients, errors = experiment.evaluate(data, epochs=1)
        self.assertAlmostEqual(
            coefficients.loc["height_ratio_is_distributed", "interaction"], 0.2
        )
        np.testing.assert_allclose(errors.interaction, 0, atol=1e-10)
        for load in (0, 1):
            shared = scores[(scores.model == "shared") & (scores.distributed == load)]
            np.testing.assert_allclose(
                shared.MAPE_pct, errors.loc[load, "shared"].abs().mean()
            )
        np.testing.assert_allclose(ratios.interaction, 0.4 * ratios.index**0.2)
        self.assertLess(np.ptp(ratios.shared), 1e-12)
        self.assertTrue(
            (scores.loc[scores.model == "interaction", "MAE_mm"] < 1e-12).all()
        )
        self.assertTrue((scores.loc[scores.model == "shared", "MAE_mm"] > 0).all())
