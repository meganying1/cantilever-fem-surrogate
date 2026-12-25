import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from beam_design import dataset
from beam_design.dataset import (
    MAX_DEFLECTION_RATIO,
    MIN_SLENDERNESS,
    RANGES,
    TARGET_COLUMNS,
    add_distributed_loads,
    features_and_targets,
    sample_uniform_rectangles,
    split_dataset,
)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.data = sample_uniform_rectangles(200, seed=1)

    def test_targets_cannot_also_be_features(self):
        with self.assertRaisesRegex(ValueError, "disjoint"):
            features_and_targets(
                self.data, feature_columns=["length_m", "peak_stress_pa"]
            )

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


class DistributedLoadTests(unittest.TestCase):
    def test_pairs_preserve_original_beams_and_total_force(self):
        training, _, _ = split_dataset(sample_uniform_rectangles(20))
        original = training.copy()
        pairs = add_distributed_loads(training)
        pd.testing.assert_frame_equal(training, original)
        self.assertTrue(pairs.index.is_unique)
        self.assertEqual(len(pairs), 2 * len(original))
        tip = pairs.loc[pairs.is_distributed == 0, original.columns]
        uniform = pairs.loc[pairs.is_distributed == 1, original.columns]
        pd.testing.assert_frame_equal(
            tip.reset_index(drop=True), original.reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(
            uniform.drop(columns=TARGET_COLUMNS).reset_index(drop=True),
            original.drop(columns=TARGET_COLUMNS).reset_index(drop=True),
        )

    def test_conflicting_generation_modes(self):
        with (
            patch("sys.argv", ["dataset", "--sections", "--loads"]),
            redirect_stderr(StringIO()),
            self.assertRaises(SystemExit) as error,
        ):
            dataset.main()
        self.assertEqual(error.exception.code, 2)

    def test_rejects_invalid_total_force(self):
        for force in (np.nan, np.inf, -1.0):
            with self.subTest(force=force), self.assertRaisesRegex(ValueError, "force"):
                add_distributed_loads(
                    sample_uniform_rectangles(3).assign(force_n=force)
                )

    def test_rejects_repeated_expansion(self):
        pairs = add_distributed_loads(sample_uniform_rectangles(3))
        with self.assertRaisesRegex(ValueError, "is_distributed"):
            add_distributed_loads(pairs)

    def test_rejects_unsupported_sections_and_missing_dimensions(self):
        beams = sample_uniform_rectangles(3)
        for invalid in (
            beams.assign(section="HollowRectangle"),
            beams.assign(inertia_m4=beams.inertia_m4 * 0.8),
            beams.assign(extreme_fiber_m=beams.height_m),
            beams.drop(columns="width_m"),
        ):
            with self.assertRaisesRegex(ValueError, "rectang"):
                add_distributed_loads(invalid)

    def test_uniform_load_matches_closed_forms(self):
        pairs = add_distributed_loads(sample_uniform_rectangles(20))
        uniform = pairs[pairs.is_distributed == 1]
        self.assertEqual(len(uniform), 20)
        inputs, targets = features_and_targets(uniform)
        length, inertia, offset, force, modulus = inputs.to_numpy().T
        np.testing.assert_allclose(
            targets.tip_deflection_m,
            force * length**3 / (8 * modulus * inertia),
            rtol=1e-10,
        )
        np.testing.assert_allclose(
            targets.peak_stress_pa,
            np.abs(force * length * offset / (2 * inertia)),
            rtol=1e-10,
        )

    def test_resplitting_shuffled_pairs_keeps_designs_together(self):
        pairs = add_distributed_loads(sample_uniform_rectangles(20)).sample(
            frac=1, random_state=5
        )
        parts = split_dataset(pairs)
        self.assertEqual([len(part) for part in parts], [28, 8, 4])
        pd.testing.assert_frame_equal(pd.concat(parts).sort_index(), pairs.sort_index())
        for part in parts:
            counts = part.groupby(dataset.FEATURE_COLUMNS).is_distributed.nunique()
            self.assertTrue((counts == 2).all())

    def test_loads_export_keeps_pairs_in_original_splits(self):
        with TemporaryDirectory() as directory:
            tip = Path(directory) / dataset.DEFAULT_PATH.name
            loads = Path(directory) / dataset.LOADS_PATH.name
            with patch.multiple(
                dataset, DEFAULT_PATH=tip, LOADS_PATH=loads, DEFAULT_SIZE=20
            ):
                with patch("sys.argv", ["dataset"]):
                    dataset.main()
                originals = {p: p.read_bytes() for p in tip.parent.glob("*.csv")}
                self.assertEqual(len(originals), 4)
                with patch("sys.argv", ["dataset", "--loads"]):
                    dataset.main()
            for path, content in originals.items():
                self.assertEqual(path.read_bytes(), content)
            pd.testing.assert_frame_equal(
                pd.read_csv(tip), sample_uniform_rectangles(20)
            )
            parts = []
            for name, count in (("train", 14), ("validation", 4), ("test", 2)):
                baseline = pd.read_csv(tip.with_stem(f"{tip.stem}_{name}"))
                pairs = pd.read_csv(loads.with_stem(f"{loads.stem}_{name}"))
                self.assertEqual(len(pairs), 2 * count)
                for flag in (0, 1):
                    rows = pairs.loc[pairs.is_distributed == flag, list(RANGES)]
                    pd.testing.assert_frame_equal(
                        rows.reset_index(drop=True), baseline[list(RANGES)]
                    )
                parts.append(pairs)
            pd.testing.assert_frame_equal(
                pd.read_csv(loads), pd.concat(parts, ignore_index=True)
            )


if __name__ == "__main__":
    unittest.main()
