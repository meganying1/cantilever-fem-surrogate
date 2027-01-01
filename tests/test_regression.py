import unittest

import numpy as np
import pandas as pd

from beam_design.dataset import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    add_distributed_loads,
    sample_uniform_rectangles,
)
from beam_design.ml.preprocessing import positive_log
from beam_design.ml.regression import add_interactions, fit, predict


class RegressionTests(unittest.TestCase):
    def test_declared_indicator_must_be_selected(self):
        pairs = add_distributed_loads(sample_uniform_rectangles(10))
        for log_linear in (False, True):
            with self.assertRaisesRegex(
                ValueError, "Include categorical columns in feature_columns"
            ):
                fit(
                    pairs,
                    feature_columns=FEATURE_COLUMNS,
                    categorical_columns=["is_distributed"],
                    log_linear=log_linear,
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

    def test_invalid_interactions_fail_before_fitting(self):
        data = pd.DataFrame(
            {
                "a": [1, 2],
                "b": [2, 3],
                "c": [3, 4],
                "a_b": [4, 5],
                "b_c": [5, 6],
                "y": [6, 7],
            }
        )
        cases = [
            (["a", "b"], [("a", "missing")], "Unknown interaction features.*missing"),
            (["a", "b"], [("a", "b"), ("a", "b")], "Duplicate interaction"),
            (["a", "b"], [("a", "b"), ("b", "a")], "Duplicate interaction"),
            (["a", "b", "a_b"], [("a", "b")], "already exists: a_b"),
            (
                ["a", "b_c", "a_b", "c"],
                [("a", "b_c"), ("a_b", "c")],
                "already exists: a_b_c",
            ),
            (
                ["a", "b", "c"],
                [("a", "b"), ("a_b", "c")],
                "Unknown interaction features.*a_b",
            ),
        ]
        for log_linear in (False, True):
            for columns, terms, message in cases:
                with (
                    self.subTest(log_linear=log_linear, terms=terms, columns=columns),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    fit(
                        data,
                        feature_columns=columns,
                        target_columns=["y"],
                        interaction_terms=terms,
                        log_linear=log_linear,
                    )

    def test_load_interaction_and_squared_feature_on_new_beams(self):
        def samples(ratios, log_linear):
            r = np.repeat(ratios, 2)
            t = np.tile([0, 1], len(ratios))
            x = np.log(r) if log_linear else r
            y = 2 - 0.7 * x - t + 0.2 * t * x + 0.1 * x**2
            return pd.DataFrame(
                {"ratio": r, "is_distributed": t, "y": np.exp(y) if log_linear else y}
            )

        for log_linear in (False, True):
            with self.subTest(log_linear=log_linear):
                fitted = fit(
                    samples([0.25, 0.5, 0.75, 1.0], log_linear),
                    feature_columns=["ratio", "is_distributed"],
                    categorical_columns=["is_distributed"],
                    target_columns=["y"],
                    interaction_terms=[("ratio", "is_distributed"), ("ratio", "ratio")],
                    log_linear=log_linear,
                )
                np.testing.assert_allclose(fitted.weights.y, [-0.7, -1, 0.2, 0.1, 2])
                test = samples([0.35, 0.62], log_linear)
                features = test[["is_distributed", "ratio"]]
                original = features.copy()
                for _ in range(2):
                    np.testing.assert_allclose(predict(features, fitted).y, test.y)
                    pd.testing.assert_frame_equal(features, original)

    def test_malformed_interaction_terms(self):
        features = pd.DataFrame({"a": [1], "b": [2]})
        for terms in ("ab", ["ab"], [("a",)], [()], [("a", 1)], [None]):
            with self.subTest(terms=terms), self.assertRaisesRegex(ValueError, "tuple"):
                add_interactions(features, terms)  # ty: ignore[invalid-argument-type]

    def test_integer_products_use_float_before_multiplication(self):
        features = pd.DataFrame({"E": [70_000_000_000]})
        expanded = add_interactions(features, [("E", "E")])
        self.assertEqual(expanded.E_E.iloc[0], 70e9**2)
        self.assertNotIn("E_E", features)

        training = pd.DataFrame({"x": [1, 2, 3, 4], "y": [1, 4, 9, 16]})
        fitted = fit(
            training,
            feature_columns=["x"],
            target_columns=["y"],
            log_linear=False,
            interaction_terms=[("x", "x")],
        )
        test = pd.DataFrame({"x": [12]}, dtype="int8")
        self.assertAlmostEqual(predict(test, fitted).y.iloc[0], 144)

    def test_rejects_nonfinite_interaction_product(self):
        with self.assertRaisesRegex(ValueError, "Nonfinite interaction values: x_x"):
            add_interactions(pd.DataFrame({"x": [1e200]}), [("x", "x")])

    def test_interaction_order_and_repeated_factors(self):
        features = pd.DataFrame({"a": [2], "b": [3]})
        terms = [("a", "b"), ("b", "a", "a"), ("a", "b", "b"), ("a", "a", "b", "b")]
        expanded = add_interactions(features, terms)
        self.assertEqual(
            expanded.iloc[0].to_dict(),
            {"a": 2, "b": 3, "a_b": 6, "b_a_a": 12, "a_b_b": 18, "a_a_b_b": 36},
        )
        with self.assertRaisesRegex(ValueError, "Duplicate interaction"):
            add_interactions(features, [("a", "a", "b"), ("b", "a", "a")])

    def test_rank_deficient_reserved_name_and_predict_mismatch(self):
        data = pd.DataFrame(
            {"a": [1.0, 2.0, 3.0], "b": [2.0, 4.0, 6.0], "y": [3.0, 6.0, 9.0]}
        )
        with self.assertRaisesRegex(ValueError, "uniquely determine"):
            fit(
                data, feature_columns=["a", "b"], target_columns=["y"], log_linear=False
            )

        reserved = pd.DataFrame({"intercept": [1.0, 2.0], "y": [2.0, 4.0]})
        with self.assertRaisesRegex(ValueError, "intercept"):
            fit(
                reserved,
                feature_columns=["intercept"],
                target_columns=["y"],
                log_linear=False,
            )

        fitted = fit(
            data, feature_columns=["a"], target_columns=["y"], log_linear=False
        )
        for bad in (data[["b"]], data[["a", "b"]]):
            with self.subTest(columns=list(bad.columns)), self.assertRaises(ValueError):
                predict(bad, fitted)

    def test_positive_log(self):
        frame = pd.DataFrame({"a": [1.0, np.e], "b": [np.e**2, 1.0]}, index=[10, 20])
        logged = positive_log(frame)
        np.testing.assert_allclose(logged.to_numpy(), [[0.0, 2.0], [1.0, 0.0]])
        self.assertEqual(list(logged.index), [10, 20])
        for bad in (0.0, -1.0, np.nan, np.inf):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "b"):
                positive_log(frame.assign(b=[1.0, bad]))
