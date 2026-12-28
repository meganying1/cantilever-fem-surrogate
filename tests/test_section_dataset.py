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
    split_dataset,
)
from beam_design.dataset.common import validate_dataset
from beam_design.dataset.sections import (
    SECTIONS,
    _sample_family,
    sample_hollow_rectangles,
    sample_sections,
    stratified_splits,
)
from beam_design.geometry import Circle, HollowRectangle


class ThicknessTests(unittest.TestCase):
    def test_stratified_variants_share_one_base_design(self):
        data = sample_hollow_rectangles(30, seed=7)
        pd.testing.assert_frame_equal(data, sample_hollow_rectangles(30, seed=7))
        self.assertEqual(len(data), 150)
        keys = ["length_m", "width_m", "height_m", "force_n", "youngs_modulus_pa"]
        groups = data.groupby(keys, sort=False)
        self.assertEqual(groups.ngroups, 30)
        self.assertTrue(groups.size().eq(5).all())
        ratios = data.wall_thickness_m / np.minimum(data.width_m, data.height_m)
        bounds = np.linspace(0.08, 0.22, 6)
        i = groups.cumcount().to_numpy()
        self.assertTrue(ratios.between(bounds[i], bounds[i + 1]).all())
        self.assertTrue((data.length_m >= MIN_SLENDERNESS * data.height_m).all())
        self.assertTrue(
            (data.tip_deflection_m <= MAX_DEFLECTION_RATIO * data.length_m).all()
        )
        for target in TARGET_COLUMNS:
            self.assertTrue((groups[target].diff().dropna() < 0).all())

    def test_splits_keep_nonadjacent_variants_together(self):
        data = sample_hollow_rectangles(30).sample(frac=1, random_state=8)
        keys = ["length_m", "width_m", "height_m", "force_n", "youngs_modulus_pa"]
        for splitter in (stratified_splits, split_dataset):
            with self.subTest(splitter=splitter.__name__):
                parts = splitter(data)
                for part, repeat, count in zip(
                    parts, splitter(data), (21, 6, 3), strict=True
                ):
                    pd.testing.assert_frame_equal(part, repeat)
                    sizes = part.groupby(keys).size()
                    self.assertEqual(len(sizes), count)
                    self.assertTrue(sizes.eq(5).all())
                pd.testing.assert_frame_equal(
                    pd.concat(parts).sort_index(), data.sort_index()
                )

    def test_numpy_counts_do_not_overflow(self):
        self.assertEqual(len(sample_hollow_rectangles(np.int8(30))), 150)
        data = _sample_family(
            HollowRectangle, 2, np.random.default_rng(1), n_thicknesses=np.int8(127)
        )
        self.assertEqual(len(data), 254)

    def test_invalid_physical_values_and_duplicate_features(self):
        data = sample_hollow_rectangles(1)
        for column, value in (
            ("length_m", np.nan),
            ("inertia_m4", 0.0),
            ("peak_stress_pa", np.inf),
        ):
            with (
                self.subTest(column=column),
                self.assertRaisesRegex(ValueError, "finite positive"),
            ):
                validate_dataset(data.assign(**{column: value}))
        with self.assertRaisesRegex(ValueError, "distinct"):
            validate_dataset(pd.concat([data, data]))

    def test_thickness_count(self):
        rng = np.random.default_rng(1)
        self.assertEqual(
            len(_sample_family(HollowRectangle, 4, rng, n_thicknesses=3)), 12
        )
        with self.assertRaises(ValueError):
            _sample_family(Circle, 4, rng, n_thicknesses=3)
        with self.assertRaises(ValueError):
            _sample_family(HollowRectangle, 4, rng, n_thicknesses=0)
        with self.assertRaises(ValueError):
            sample_hollow_rectangles(0)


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
