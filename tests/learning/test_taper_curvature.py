import unittest
from importlib import import_module

import numpy as np

from beam_design.ml import regression

experiment = import_module("experiments.29_taper_curvature.experiment")


class TaperCurvatureTests(unittest.TestCase):
    def test_quadratic_terms_use_log_ratio_and_load_flag(self):
        grid = experiment.loads.designs()
        x = np.log(grid.height_ratio)
        t = grid.is_distributed
        for separate in (False, True):
            with self.subTest(separate=separate):
                log_g = -1 - 0.6 * x - t + 0.2 * t * x + 0.1 * x**2
                if separate:
                    log_g += 0.04 * t * x**2
                data = grid.assign(g=np.exp(log_g))
                fit = experiment.fit_quadratic(
                    data[data.split == "training"], separate=separate
                )
                self.assertAlmostEqual(
                    fit.weights.loc["height_ratio_height_ratio", "g"], 0.1
                )
                self.assertEqual(len(fit.weights), 6 if separate else 5)
                if separate:
                    self.assertAlmostEqual(
                        fit.weights.loc[
                            "height_ratio_height_ratio_is_distributed", "g"
                        ],
                        0.04,
                    )
                unseen = grid[grid.taper == "unseen"]
                prediction = regression.predict(unseen[experiment.FEATURES], fit)
                np.testing.assert_allclose(prediction["g"], data.loc[unseen.index, "g"])

    def test_scores_restore_units_and_keep_matched_test_groups(self):
        data = experiment.loads.designs()
        x = np.log(data.height_ratio)
        data["g"] = np.exp(-1 + x**2 * (0.1 + 0.04 * data.is_distributed))
        data[experiment.TARGET] = data.g * experiment.loads.previous.scale(data)
        scores, errors, _ = experiment.evaluate(data, epochs=1)
        self.assertEqual(errors.shape, (38, 6))
        self.assertTrue((scores.groupby("model").size() == 4).all())
        self.assertLess(
            scores[scores.model == "separate curvature"].MAE_mm.max(), 1e-12
        )
        self.assertGreater(scores[scores.model == "shared curvature"].MAE_mm.min(), 0)
        test = data[(data.split == "longer") & (data.is_distributed == 1)]
        signed = test.height_ratio.map(errors.loc[1, "shared curvature"])
        expected_mm = (signed.abs() / 100 * test[experiment.TARGET]).mean() * 1000
        actual = scores.set_index(["model", "split", "distributed"]).loc[
            ("shared curvature", "longer", 1), "MAE_mm"
        ]
        self.assertAlmostEqual(actual, expected_mm)
