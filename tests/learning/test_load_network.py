import unittest
from importlib import import_module
from unittest.mock import patch

import numpy as np

from beam_design.dataset import (
    FEATURE_COLUMNS,
    add_distributed_loads,
    sample_uniform_rectangles,
)

experiment = import_module("experiments.20_load_network.experiment")


class LoadNetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = add_distributed_loads(sample_uniform_rectangles(32))
        cls.validation = add_distributed_loads(sample_uniform_rectangles(8, seed=1))

    def test_compare_same_beams_at_both_training_budgets(self):
        with patch.object(experiment.nn, "fit", wraps=experiment.nn.fit) as fit:
            errors = experiment.evaluate(
                self.training, self.validation, depths=(2,), seeds=(0,), epochs=2
            )
        self.assertEqual(len(errors), 6)
        self.assertTrue(np.isfinite(errors[experiment.METRICS]).all().all())
        self.assertEqual(errors.groupby(["Model", "Load"]).size().tolist(), [1] * 6)
        self.assertEqual(
            [call.kwargs["epochs"] for call in fit.call_args_list], [2, 2, 1, 2]
        )
        for call, flags in zip(
            fit.call_args_list, [{0}, {1}, {0, 1}, {0, 1}], strict=True
        ):
            _, train, valid = call.args
            self.assertEqual(set(train.is_distributed), flags)
            self.assertEqual(set(valid.is_distributed), flags)
            self.assertEqual(len(valid), 8 * len(flags))
            columns = (
                FEATURE_COLUMNS
                if len(flags) == 1
                else [*FEATURE_COLUMNS, "is_distributed"]
            )
            self.assertEqual(call.kwargs["feature_columns"], columns)

    def test_rejects_leakage_and_incomplete_pairs(self):
        for invalid in (self.training, self.validation.iloc[1:]):
            with self.assertRaises(ValueError):
                experiment.evaluate(self.training, invalid)

    def test_rejects_unequal_update_counts(self):
        small = add_distributed_loads(sample_uniform_rectangles(12))
        with self.assertRaisesRegex(ValueError, "update count"):
            experiment.evaluate(small, self.validation)
