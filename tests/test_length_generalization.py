import unittest
from importlib import import_module

import numpy as np
import pandas as pd

from beam_design.dataset import TARGET_COLUMNS, valid_designs

experiment = import_module("experiments.18_length_generalization.experiment")


class LengthGeneralizationTests(unittest.TestCase):
    def test_independent_bands(self):
        streams = np.random.SeedSequence(18).spawn(len(experiment.BANDS))
        widths = set()
        for bounds, stream in zip(experiment.BANDS, streams, strict=True):
            draws, rows = experiment.sample_band(
                bounds, np.random.default_rng(stream), 50
            )
            self.assertEqual(len(rows), 50)
            self.assertEqual(valid_designs(draws).sum(), 50)
            self.assertTrue(rows.length_m.between(*bounds).all())
            self.assertTrue((rows.length_m >= 10 * rows.height_m).all())
            self.assertTrue((rows.tip_deflection_m <= 0.1 * rows.length_m).all())
            self.assertTrue(widths.isdisjoint(rows.width_m))
            widths.update(rows.width_m)
            np.testing.assert_allclose(
                rows.tip_deflection_m,
                rows.force_n
                * rows.length_m**3
                / (3 * rows.youngs_modulus_pa * rows.inertia_m4),
            )
            np.testing.assert_allclose(
                rows.peak_stress_pa,
                rows.force_n * rows.length_m * rows.extreme_fiber_m / rows.inertia_m4,
            )

    def test_units_and_ratio_of_sums(self):
        actual = pd.DataFrame([[0.001, 2e6], [0.003, 8e6]], columns=TARGET_COLUMNS)
        predicted = pd.DataFrame([[0.002, 1e6], [0.002, 9e6]], columns=TARGET_COLUMNS)
        np.testing.assert_allclose(
            list(experiment.score(actual, predicted).values()), [1, 1, 50, 20]
        )
