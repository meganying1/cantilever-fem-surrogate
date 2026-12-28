import unittest
from importlib import import_module
from unittest.mock import patch

import numpy as np
import pandas as pd

from beam_design.dataset import FEATURE_COLUMNS, TARGET_COLUMNS
from beam_design.dataset.sections import sample_hollow_rectangles, stratified_splits

experiment = import_module("experiments.25_feature_representation.experiment")


class FeatureRepresentationTests(unittest.TestCase):
    def setUp(self):
        self.train, self.valid, _ = stratified_splits(sample_hollow_rectangles(40))

    def test_rejects_shared_designs_with_different_thicknesses(self):
        group = next(iter(self.train.groupby(experiment.BASE)))[1]
        with self.assertRaisesRegex(ValueError, "base design"):
            experiment.evaluate(group.iloc[:1], group.iloc[1:], epochs=1)

    def test_all_four_networks_score_in_physical_units(self):
        dimensions = [
            "length_m",
            "width_m",
            "height_m",
            "force_n",
            "youngs_modulus_pa",
            "wall_thickness_m",
        ]
        offset = pd.Series([0.002, 3e6], index=TARGET_COLUMNS)
        with (
            patch.object(experiment.nn, "fit") as fit,
            patch.object(experiment.nn, "predict") as predict,
        ):
            shifted = self.valid[TARGET_COLUMNS] + offset
            predict.side_effect = [shifted, shifted, np.log(shifted), np.log(shifted)]
            scores = experiment.evaluate(self.train, self.valid, seeds=(0,))
        self.assertEqual(scores.Model.tolist(), list("ABCD"))
        for name, call, prediction, features in zip(
            scores.Model,
            fit.call_args_list,
            predict.call_args_list,
            [dimensions, FEATURE_COLUMNS, dimensions, FEATURE_COLUMNS],
            strict=True,
        ):
            self.assertEqual(call.kwargs["feature_columns"], features)
            for source, frame in zip(
                [self.train, self.valid], call.args[1:3], strict=True
            ):
                expected = source[[*features, *TARGET_COLUMNS]]
                if name in ("C", "D"):
                    expected = np.log(expected)
                pd.testing.assert_frame_equal(frame, expected)
            pd.testing.assert_frame_equal(prediction.args[0], call.args[2][features])
        np.testing.assert_allclose(scores.iloc[:, 2:].to_numpy(), [[2, 3, 4, 9]] * 4)

    def test_one_fit_per_configuration_and_seed(self):
        scores = experiment.evaluate(self.train, self.valid, seeds=(0, 1), epochs=1)
        self.assertEqual(
            scores.groupby("Model").Seed.apply(list).to_dict(),
            {name: [0, 1] for name in "ABCD"},
        )
        self.assertTrue(np.isfinite(scores.iloc[:, 2:]).all().all())
