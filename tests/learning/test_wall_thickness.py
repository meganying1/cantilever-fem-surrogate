import unittest
from importlib import import_module

import numpy as np
import pandas as pd

from beam_design.dataset import TARGET_COLUMNS
from beam_design.dataset.sections import sample_hollow_rectangles, stratified_splits

experiment = import_module("experiments.23_wall_thickness.experiment")


class WallThicknessTests(unittest.TestCase):
    def setUp(self):
        self.train, self.valid, _ = stratified_splits(sample_hollow_rectangles(40))

    def test_rejects_leakage_even_when_thickness_differs(self):
        with self.assertRaisesRegex(ValueError, "base design"):
            experiment.evaluate(self.train.iloc[:1], self.train.iloc[1:5], epochs=1)

    def test_irreducible_mse_uses_each_design_mean_and_display_units(self):
        design = (
            self.valid.groupby(experiment.BASE)
            .get_group(tuple(self.valid[experiment.BASE].iloc[0]))
            .copy()
        )
        design["tip_deflection_m"] = np.arange(3, 8) / 1000
        design["peak_stress_pa"] = np.arange(10, 30, 4) * 1e6
        other = design.assign(
            length_m=design.length_m * 2, tip_deflection_m=0.02, peak_stress_pa=50e6
        )
        np.testing.assert_allclose(experiment.irreducible_mse(design), [2, 32])
        combined = pd.concat([design, other], ignore_index=True)
        np.testing.assert_allclose(experiment.irreducible_mse(combined), [1, 16])

    def test_sweep_is_a_single_physical_design(self):
        sweep = experiment.validation_sweep(self.valid)
        self.assertEqual(len(sweep[experiment.BASE].drop_duplicates()), 1)
        self.assertTrue(sweep.wall_thickness_m.is_monotonic_increasing)
        b, h, t = sweep.width_m, sweep.height_m, sweep.wall_thickness_m
        inertia = (b * h**3 - (b - 2 * t) * (h - 2 * t) ** 3) / 12
        np.testing.assert_allclose(sweep.inertia_m4, inertia)
        np.testing.assert_allclose(
            sweep.tip_deflection_m,
            sweep.force_n * sweep.length_m**3 / (3 * sweep.youngs_modulus_pa * inertia),
        )
        np.testing.assert_allclose(
            sweep.peak_stress_pa, sweep.force_n * sweep.length_m * h / (2 * inertia)
        )

    def test_six_models_and_missing_thickness(self):
        scores, curves = experiment.evaluate(
            self.train, self.valid, seeds=(1, 2), epochs=1
        )
        self.assertEqual(
            scores.groupby("Model").size().to_dict(),
            dict(zip("ABCDEF", [1, 1, 1, 2, 2, 2], strict=True)),
        )
        for model in "DEF":
            runs = [curves[f"{model}:{seed}"] for seed in (1, 2)]
            np.testing.assert_allclose(curves[model], np.mean(runs, axis=0))
        for model in ("A", "D:1", "D:2"):
            for target in TARGET_COLUMNS:
                response = curves[model][target]
                np.testing.assert_allclose(response, response.iloc[0], rtol=1e-5)
        np.testing.assert_allclose(curves["C"], curves["Analytical"], rtol=1e-10)
        self.assertTrue((scores.filter(like="MSE") >= 0).all().all())
