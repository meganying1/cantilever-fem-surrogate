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
