import unittest
from importlib import import_module

import numpy as np

experiment = import_module("experiments.31_taper_stress.experiment")


class TaperStressTests(unittest.TestCase):
    def test_holdout(self):
        grid = experiment.designs()
        for name in ("length_m", "height_ratio"):
            self.assertTrue((grid.groupby(name).split.nunique() == 1).all())
        test = grid[grid.split == "test"]
        self.assertEqual(test.height_ratio.nunique(), 30)
        self.assertTrue((test.groupby("height_ratio").length_m.nunique() == 4).all())
        self.assertEqual(test.length_m.nunique(), 4)
        self.assertEqual(len(test[test.height_ratio < experiment.TRAIN_MIN]), 32)
        self.assertEqual(len(test[test.height_ratio == 0.5]), 4)
        self.assertFalse(np.isclose(grid[grid.split != "test"].height_ratio, 0.5).any())

    def test_peak_against_theory(self):
        for ratio, factor in ((0.15, 100 / 51), (0.25, 4 / 3), (0.5, 1), (1.0, 1)):
            peak = experiment.fem_peak(0.5, ratio, 64)
            self.assertAlmostEqual(
                peak / experiment.root_stress(0.5), factor, delta=1e-4
            )
            self.assertAlmostEqual(experiment.reference_factor(ratio), factor)

    def test_known_piecewise_response(self):
        data = experiment.designs()
        x = np.maximum(np.log(0.5 / data.height_ratio), 0)
        data["factor"] = np.exp(0.3 * x**2)
        data["root_pa"] = experiment.root_stress(data.length_m)
        data["peak_pa"] = data.root_pa * data.factor
        errors = experiment.evaluate(data, epochs=1)
        self.assertEqual(errors.shape, (120, 7))
        np.testing.assert_allclose(errors.Piecewise, 0, atol=1e-8)
        clamp = data[data.height_ratio >= experiment.THRESHOLD]
        with self.assertRaisesRegex(ValueError, "below 0.5"):
            experiment.piecewise(clamp, data)

    def test_mae_keeps_regimes_separate_and_weights_each_beam_equally(self):
        test = experiment.designs().query("split == 'test'")
        r = test.height_ratio
        magnitudes = np.select([r < 0.25, r < 0.5, r == 0.5], [8, 4, 2], default=1)
        signed = magnitudes * np.where(test.length_m < 0.5, -1e6, 1e6)
        errors = test.assign(error=signed).set_index(["height_ratio", "length_m"])
        scores = experiment.summarize(errors[["error"]])["error"]
        self.assertEqual(scores["Extrapolation"], 8)
        self.assertEqual(scores["Interior peak (in range)"], 4)
        self.assertEqual(scores["Threshold"], 2)
        self.assertEqual(scores["Clamp peak above threshold"], 1)
        self.assertAlmostEqual(scores["Interpolation"], (7 * 4 + 2 + 14) / 22)
