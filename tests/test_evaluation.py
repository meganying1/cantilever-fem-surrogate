import unittest

import numpy as np
import pandas as pd

from beam_design.ml.evaluation import regression_metrics


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.actual = pd.DataFrame({"deflection": [1.0, 2.0], "stress": [10.0, 20.0]})

    def test_errors_are_reported_per_target(self):
        predicted = self.actual.assign(deflection=[1.0, -1.0], stress=[8.0, 21.0])
        result = regression_metrics(self.actual, predicted)
        np.testing.assert_allclose(result.loc["deflection"], [1.5, 3.0, 1.5])
        np.testing.assert_allclose(result.loc["stress"], [1.5, 2.0, 0.2])

    def test_nonfinite_values_in_either_frame(self):
        for value in (np.nan, np.inf, -np.inf, pd.NA):
            invalid = self.actual.astype("Float64")
            invalid.loc[1, "stress"] = value
            for a, p in ((invalid, self.actual), (self.actual, invalid)):
                with (
                    self.subTest(value=value),
                    self.assertRaisesRegex(ValueError, "finite"),
                ):
                    regression_metrics(a, p)

    def test_empty_rows_or_columns(self):
        for empty in (self.actual.iloc[:0], self.actual.iloc[:, :0]):
            with self.assertRaises(ValueError):
                regression_metrics(empty, empty)

    def test_misalignment_and_zero_reference(self):
        for invalid in (
            self.actual.iloc[::-1],
            self.actual.iloc[:, ::-1],
            self.actual * 0,
        ):
            with self.assertRaises(ValueError):
                regression_metrics(invalid, self.actual)
