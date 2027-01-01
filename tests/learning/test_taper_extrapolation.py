import unittest
from importlib import import_module

import numpy as np

experiment = import_module("experiments.30_taper_extrapolation.experiment")


class TaperExtrapolationTests(unittest.TestCase):
    def test_ratios_and_lengths_are_held_out_and_loads_paired(self):
        grid = experiment.designs()
        train = grid[grid.split == "training"]
        valid = grid[grid.split == "validation"]
        test = grid[grid.taper == "unseen"]
        self.assertEqual(train.height_ratio.min(), experiment.TRAIN_MIN)
        self.assertEqual(train.height_ratio.max(), experiment.TRAIN_MAX)
        for left, right in ((train, valid), (train, test), (valid, test)):
            self.assertFalse(left.height_ratio.isin(right.height_ratio).any())
            self.assertFalse(left.length_m.isin(right.length_m).any())
        self.assertTrue(
            test.length_m.between(train.length_m.min(), train.length_m.max()).all()
        )
        self.assertTrue(
            (
                grid.groupby(["length_m", "height_ratio"])
                .is_distributed.agg(list)
                .map(tuple)
                == (0, 1)
            ).all()
        )
        groups = {region: test[test.split == region] for region in experiment.REGIONS}
        self.assertTrue((groups["below"].height_ratio < experiment.TRAIN_MIN).all())
        self.assertTrue(
            groups["interior"]
            .height_ratio.between(
                experiment.TRAIN_MIN, experiment.TRAIN_MAX, inclusive="neither"
            )
            .all()
        )
        self.assertTrue((groups["above"].height_ratio > experiment.TRAIN_MAX).all())
        for group in groups.values():
            self.assertEqual(set(group.length_m), set(test.length_m))
        # Fresh test ratios do not reuse the old midpoint grid.
        old = experiment.loads.designs()
        old_ratios = old.loc[old.taper == "unseen", "height_ratio"].unique()
        self.assertFalse(
            np.isclose(test.height_ratio.unique()[:, None], old_ratios).any()
        )

    def test_quadratic_recovers_known_relationship_in_all_regions(self):
        grid = experiment.designs()
        x = np.log(grid.height_ratio)
        t = grid.is_distributed
        data = grid.assign(g=np.exp(-1 + (0.1 + 0.04 * t) * x**2))
        data[experiment.TARGET] = data.g * experiment.loads.previous.scale(data)
        scores, errors, _ = experiment.previous.evaluate(data, epochs=1)
        self.assertEqual(set(scores.split), set(experiment.REGIONS))
        self.assertTrue((scores.groupby("model").size() == 6).all())
        self.assertEqual(errors.shape, (70, 6))
        self.assertLess(
            scores.loc[scores.model == "separate curvature", "MAE_mm"].max(), 1e-12
        )
