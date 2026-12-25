import unittest

import numpy as np

from beam_design.dataset import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    add_distributed_loads,
    sample_uniform_rectangles,
)
from beam_design.ml.regression import fit, predict


class RegressionTests(unittest.TestCase):
    def test_declared_indicator_must_be_selected(self):
        pairs = add_distributed_loads(sample_uniform_rectangles(10))
        for log_linear in (False, True):
            with self.assertRaisesRegex(ValueError, "is_distributed"):
                fit(
                    pairs, categorical_columns=["is_distributed"], log_linear=log_linear
                )

    def test_log_model_recovers_both_load_cases_on_new_beams(self):
        training = add_distributed_loads(sample_uniform_rectangles(30))
        validation = add_distributed_loads(sample_uniform_rectangles(10, seed=1))
        columns = [*FEATURE_COLUMNS, "is_distributed"]
        fitted = fit(
            training, feature_columns=columns, categorical_columns=["is_distributed"]
        )
        predictions = predict(validation[columns], fitted)
        np.testing.assert_allclose(predictions, validation[TARGET_COLUMNS], rtol=1e-10)

    def test_invalid_log_values_fail_before_solving_or_predicting(self):
        training = sample_uniform_rectangles(20)
        fitted = fit(training)
        for value in (0, -1, np.nan, np.inf):
            with self.subTest(value=value):
                for column in ("length_m", "tip_deflection_m"):
                    invalid = training.copy()
                    invalid.loc[0, column] = value
                    with self.assertRaisesRegex(ValueError, column):
                        fit(invalid)
                with self.assertRaisesRegex(ValueError, "length_m"):
                    predict(training[FEATURE_COLUMNS].assign(length_m=value), fitted)

    def test_indicator_configuration_is_independent_of_caller(self):
        pairs = add_distributed_loads(sample_uniform_rectangles(15))
        flags = ["is_distributed"]
        columns = FEATURE_COLUMNS + flags
        fitted = fit(pairs, feature_columns=columns, categorical_columns=flags)
        flags.clear()
        np.testing.assert_allclose(
            predict(pairs[columns], fitted), pairs[TARGET_COLUMNS], rtol=1e-10
        )

    def test_raw_indicator_recovers_fixed_shift(self):
        pairs = add_distributed_loads(sample_uniform_rectangles(15))
        columns = ["length_m", "is_distributed"]
        pairs["response"] = 2 * pairs.length_m - 3 * pairs.is_distributed + 7
        fitted = fit(
            pairs,
            feature_columns=columns,
            categorical_columns=["is_distributed"],
            target_columns=["response"],
            log_linear=False,
        )
        np.testing.assert_allclose(fitted.weights.response, [2, -3, 7])
        np.testing.assert_allclose(
            predict(pairs[columns[::-1]], fitted).response, pairs.response
        )

    def test_raw_constant_decimal_and_nonfinite_target(self):
        training = sample_uniform_rectangles(10)
        for invalid in (
            training.assign(length_m=0.3),
            training.assign(peak_stress_pa=np.inf),
        ):
            with self.assertRaises(ValueError):
                fit(invalid, log_linear=False)

    def test_load_selection_is_explicit(self):
        pairs = add_distributed_loads(sample_uniform_rectangles(15))
        with self.assertRaisesRegex(ValueError, "feature_columns"):
            fit(pairs)
        with self.assertRaisesRegex(ValueError, "categorical_columns"):
            fit(pairs, feature_columns=[*FEATURE_COLUMNS, "is_distributed"])
        baseline = fit(pairs, feature_columns=FEATURE_COLUMNS)
        self.assertNotIn("is_distributed", baseline.weights.index)
