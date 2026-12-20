import unittest

import numpy as np
import pandas as pd

from beam_design.dataset import (
    MAX_DEFLECTION_RATIO,
    MIN_SLENDERNESS,
    RANGES,
    features_and_targets,
    sample_uniform_rectangles,
    split_dataset,
)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.data = sample_uniform_rectangles(200, seed=1)

    def test_same_seed_gives_same_rows(self):
        pd.testing.assert_frame_equal(self.data, sample_uniform_rectangles(200, seed=1))
        self.assertFalse(self.data.equals(sample_uniform_rectangles(200, seed=2)))

    def test_split_preserves_every_row_once(self):
        splits = split_dataset(self.data)
        self.assertEqual([len(part) for part in splits], [140, 40, 20])
        pd.testing.assert_frame_equal(pd.concat(splits).sort_index(), self.data)
        for part, repeat in zip(splits, split_dataset(self.data), strict=True):
            pd.testing.assert_frame_equal(part, repeat)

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
        inputs, targets = features_and_targets(self.data)
        self.assertEqual(list(targets), ["tip_deflection_m", "peak_stress_pa"])
        length, inertia, offset, force, modulus = inputs.to_numpy().T
        tip, stress = targets.to_numpy().T
        np.testing.assert_allclose(
            tip, force * length**3 / (3 * modulus * inertia), rtol=1e-10
        )
        # For a uniform cantilever under a tip load, the peak is at the wall.
        np.testing.assert_allclose(stress, np.abs(force * length * offset / inertia))


if __name__ == "__main__":
    unittest.main()
