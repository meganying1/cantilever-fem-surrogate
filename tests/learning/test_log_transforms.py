import unittest
from importlib import import_module

import numpy as np
import pandas as pd

from beam_design.dataset import FEATURE_COLUMNS, TARGET_COLUMNS
from beam_design.dataset.sections import sample_hollow_rectangles, stratified_splits

experiment = import_module("experiments.24_log_transforms.experiment")


class LogTransformTests(unittest.TestCase):
    def test_raw_baseline_preserves_original_data(self):
        data = sample_hollow_rectangles(2)
        raw = experiment.transform(data, [])
        pd.testing.assert_frame_equal(raw, data)
        raw.loc[:, "inertia_m4"] = 0.0
        self.assertTrue((data.inertia_m4 > 0).all())

    def test_logs_only_selected_columns_on_a_copy(self):
        data = pd.DataFrame(
            {"force_n": [1.0, np.e], "length_m": [np.e, 1.0], "flag": [0, 1]},
            index=[7, 3],
        )
        original = data.copy()
        result = experiment.transform(data, ["length_m", "force_n"])
        expected = original.assign(force_n=[0.0, 1.0], length_m=[1.0, 0.0])
        pd.testing.assert_frame_equal(result, expected)
        pd.testing.assert_frame_equal(data, original)

    def test_invalid_log_values_identify_the_column(self):
        for value in (0.0, -1.0, np.inf, -np.inf, np.nan):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "inertia_m4"),
            ):
                experiment.transform(
                    pd.DataFrame({"inertia_m4": [1.0, value]}), ["inertia_m4"]
                )

    def test_validation_errors_convert_units_before_squaring(self):
        actual = pd.DataFrame(
            {"tip_deflection_m": [0.002, 0.004], "peak_stress_pa": [4e6, 6e6]}
        )
        predicted = pd.DataFrame(
            {"tip_deflection_m": [0.003, 0.001], "peak_stress_pa": [2e6, 10e6]}
        )
        errors = experiment.validation_errors(actual, predicted)
        self.assertAlmostEqual(errors["MAE (mm)"], 2)
        self.assertAlmostEqual(errors["MAE (MPa)"], 3)
        self.assertAlmostEqual(errors["MSE (mm²)"], 5)
        self.assertAlmostEqual(errors["MSE (MPa²)"], 10)

    def test_standardization_uses_training_rows_only(self):
        train, valid, _ = stratified_splits(sample_hollow_rectangles(40))
        fitted = experiment.fit_network(train, valid, seed=0, epochs=1)
        pd.testing.assert_series_equal(
            fitted.feature_means, train[FEATURE_COLUMNS].mean()
        )
        pd.testing.assert_series_equal(
            fitted.target_means, train[TARGET_COLUMNS].mean()
        )
