import unittest
from dataclasses import fields

import numpy as np
import pandas as pd

from beam_design.dataset import (
    FEATURE_COLUMNS,
    MAX_DEFLECTION_RATIO,
    MIN_SLENDERNESS,
    RANGES,
    TARGET_COLUMNS,
    features_and_targets,
)
from beam_design.dataset.sections import SECTIONS, sample_sections, stratified_splits


class SectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = sample_sections(100)
        cls.train, cls.val, cls.test = stratified_splits(cls.data)

    def test_reproducible_disjoint_strata(self):
        repeat = sample_sections(100)
        pd.testing.assert_frame_equal(self.data, repeat)
        parts = self.train, self.val, self.test
        for part, other, n in zip(
            parts, stratified_splits(repeat), (70, 20, 10), strict=True
        ):
            pd.testing.assert_frame_equal(part, other)
            self.assertEqual(
                part.section.value_counts().to_dict(), {k.__name__: n for k in SECTIONS}
            )
        combined = pd.concat(parts)
        self.assertFalse(combined.duplicated(FEATURE_COLUMNS).any())
        pd.testing.assert_frame_equal(combined.sort_index(), self.data)

    def test_dimensions_and_magnitudes(self):
        for kind in SECTIONS:
            rows = self.data[self.data.section == kind.__name__]
            for row in rows.itertuples():
                section = kind(
                    **{f.name: getattr(row, f.name + "_m") for f in fields(kind)}
                )
                self.assertEqual(row.inertia_m4, section.inertia)
                self.assertEqual(row.extreme_fiber_m, abs(section.extreme_fiber_offset))
                self.assertGreaterEqual(row.length_m, MIN_SLENDERNESS * section.height)
        x, y = features_and_targets(self.data)
        self.assertEqual(list(x), FEATURE_COLUMNS)
        self.assertEqual(list(y), TARGET_COLUMNS)
        for frame in (x, y):
            self.assertTrue((np.isfinite(frame) & (frame > 0)).all().all())
        for key in ("length_m", "force_n", "youngs_modulus_pa"):
            self.assertTrue(x[key].between(*RANGES[key]).all())
        length, inertia, c, force, modulus = x.to_numpy().T
        self.assertTrue((y.tip_deflection_m <= MAX_DEFLECTION_RATIO * length).all())
        np.testing.assert_allclose(
            y.tip_deflection_m, force * length**3 / (3 * modulus * inertia), rtol=1e-10
        )
        np.testing.assert_allclose(
            y.peak_stress_pa, force * length * c / inertia, rtol=1e-10
        )
