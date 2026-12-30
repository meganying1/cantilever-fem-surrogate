import unittest
from importlib import import_module
from unittest.mock import patch

import numpy as np

experiment = import_module("experiments.26_fem_surrogate.experiment")


class FEMSurrogateTests(unittest.TestCase):
    def test_whole_lengths_held_out_with_matching_tapers(self):
        grid = experiment.designs()
        self.assertFalse(grid.duplicated(experiment.FEATURES).any())
        self.assertTrue((grid.groupby("length_m").split.nunique() == 1).all())
        training = grid[grid.split == "training"]
        self.assertEqual(len(training), 560)
        for split, group in grid.groupby("split"):
            self.assertEqual(set(group.height_ratio), set(training.height_ratio))
            if split == "longer":
                self.assertGreater(group.length_m.min(), training.length_m.max())
            elif split != "training":
                self.assertGreater(group.length_m.min(), training.length_m.min())
                self.assertLess(group.length_m.max(), training.length_m.max())

    def test_fem_labels_and_single_target_training(self):
        grid = experiment.designs().groupby("split").sample(8, random_state=26)
        with patch.object(experiment, "designs", return_value=grid):
            data = experiment.dataset()
        for row in data.itertuples():
            beam = experiment.make_beam(row.length_m, row.height_ratio)
            reference = experiment.analytical.tip_deflection(
                beam, experiment.MATERIAL, experiment.LOAD
            )
            self.assertLess(abs(row.tip_deflection_m / reference - 1), 1e-5)
        scores = experiment.evaluate(data, epochs=1, seeds=(0,))
        self.assertEqual(len(scores), 4)
        self.assertTrue((scores.n == 8).all())
        self.assertTrue(np.isfinite(scores.MAE_mm).all())
        self.assertTrue((scores.max_mm >= scores.MAE_mm).all())

    def test_exponents_hold_taper_fixed_on_shuffled_grid(self):
        plot = import_module("experiments.26_fem_surrogate.plot")
        grid = experiment.designs().sample(frac=1, random_state=1)
        values = grid.length_m**3 / grid.height_ratio
        slopes = plot.exponents(grid, values.to_frame("cubic"))
        self.assertEqual(len(slopes), 49 * 20)
        np.testing.assert_allclose(slopes["cubic"], 3)
        self.assertAlmostEqual(slopes.index.get_level_values("midpoint").max(), 0.785)
