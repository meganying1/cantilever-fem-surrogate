import unittest

import numpy as np
import pandas as pd

from beam_design.dataset import (
    MAX_DEFLECTION_RATIO,
    MIN_SLENDERNESS,
    RANGES,
    sample_uniform_rectangles,
)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.data = sample_uniform_rectangles(200, seed=1)

    def test_same_seed_gives_same_rows(self):
        pd.testing.assert_frame_equal(self.data, sample_uniform_rectangles(200, seed=1))
        self.assertFalse(self.data.equals(sample_uniform_rectangles(200, seed=2)))

    def test_samples_stay_in_range(self):
        for name, (low, high) in RANGES.items():
            with self.subTest(column=name):
                self.assertTrue(self.data[name].between(low, high).all())

    def test_invalid_designs_are_resampled(self):
        d = self.data
        self.assertEqual(len(d), 200)
        self.assertTrue((d.length_m / d.height_m >= MIN_SLENDERNESS).all())
        self.assertTrue((d.tip_deflection_m / d.length_m <= MAX_DEFLECTION_RATIO).all())

    def test_section_properties(self):
        d = self.data
        np.testing.assert_allclose(d.inertia_m4, d.width_m * d.height_m**3 / 12)
        np.testing.assert_allclose(d.extreme_fiber_m, d.height_m / 2)

    def test_labels_match_closed_forms(self):
        d = self.data
        stiffness = 3 * d.youngs_modulus_pa * d.inertia_m4
        np.testing.assert_allclose(
            d.tip_deflection_m, d.force_n * d.length_m**3 / stiffness, rtol=1e-10
        )
        np.testing.assert_allclose(
            d.root_stress_pa, d.force_n * d.length_m * d.extreme_fiber_m / d.inertia_m4
        )


if __name__ == "__main__":
    unittest.main()
