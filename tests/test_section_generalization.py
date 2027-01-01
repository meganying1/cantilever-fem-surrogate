import unittest
from importlib import import_module

import numpy as np
import pandas as pd

from beam_design.dataset import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    features_and_targets,
)
from beam_design.dataset.sections import sample_sections, stratified_splits
from beam_design.ml.regression import fit, predict
from beam_design.ml.sections import THEORY, coverage


class SectionGeneralizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.val, _ = stratified_splits(sample_sections(100))

    def test_joint_coverage_is_stricter_than_ranges(self):
        # Simplex with vertices at ones and one doubled coordinate per vertex.
        train = pd.DataFrame(
            1 + np.vstack([np.zeros(5), np.eye(5)]), columns=FEATURE_COLUMNS
        )
        val = pd.DataFrame([[v] * 5 for v in [1.1, 1.8, 2.1]], columns=FEATURE_COLUMNS)
        for log in (True, False):
            self.assertEqual(
                list(coverage(train, val, log=log)),
                ["inside hull", "ranges only", "outside ranges"],
            )
        with self.assertRaises(ValueError):
            coverage(train, val.assign(length_m=-1.0), log=True)
        with self.assertRaises(ValueError):
            coverage(train.assign(length_m=1.0), val, log=False)
        for bad_train, bad_val in (
            (train, val.assign(length_m=np.nan)),
            (train.assign(length_m=[np.nan, *train.length_m.iloc[1:]]), val),
        ):
            with self.subTest(), self.assertRaises(ValueError):
                coverage(bad_train, bad_val, log=False)

    def test_matched_training_and_transfer(self):
        experiment = import_module("experiments.15_section_generalization.experiment")
        rectangles = self.train[self.train.section == "Rectangle"]
        mixed = experiment.balanced_sample(self.train, len(rectangles))
        self.assertEqual(len(mixed), len(rectangles))
        self.assertTrue(mixed.index.isin(self.train.index).all())
        self.assertTrue(mixed.section.value_counts().between(7, 8).all())
        x, y = features_and_targets(self.val)
        for train in (mixed, rectangles, self.train):
            fitted = fit(train)
            np.testing.assert_allclose(fitted.weights, THEORY, atol=1e-10)
            np.testing.assert_allclose(predict(x, fitted), y, rtol=1e-10)

    def test_rectangle_match_for_two_circles(self):
        plot = import_module("experiments.15_section_generalization.plot")
        d = np.array([0.006, 0.020])
        beams = pd.DataFrame(
            {"extreme_fiber_m": d / 2, "inertia_m4": np.pi * d**4 / 64}
        )
        self.assertEqual(plot.rectangle_match(beams).tolist(), [False, True])
        rectangles = self.train[self.train.section == "Rectangle"]
        self.assertTrue(plot.rectangle_match(rectangles).all())

    def test_error_summary_units_and_percentiles(self):
        experiment = import_module("experiments.15_section_generalization.experiment")
        actual = pd.DataFrame([[0.001, 1e6], [0.002, 2e6]], columns=TARGET_COLUMNS)
        predicted = pd.DataFrame([[0.004, 1e6], [-0.002, 12e6]], columns=TARGET_COLUMNS)
        summary = experiment.error_summary(actual, predicted)
        np.testing.assert_allclose(
            summary.loc["Deflection (mm)"], [3.5, np.sqrt(12.5), 3.5, 3.95]
        )
        np.testing.assert_allclose(
            summary.loc["Stress (MPa)"], [5, np.sqrt(50), 5, 9.5]
        )
        with self.assertRaises(ValueError):
            experiment.error_summary(actual, predicted.iloc[::-1])

    def test_coverage_metrics_normalize_before_or_after_aggregation(self):
        experiment = import_module("experiments.15_section_generalization.experiment")
        actual = pd.DataFrame(
            [[0.001, 1e6], [0.002, 2e6], [0.010, 10e6], [0.100, 100e6]],
            columns=TARGET_COLUMNS,
        )
        predicted = pd.DataFrame(
            [[0.002, 2e6], [0.002, 2e6], [0.011, 11e6], [0.110, 110e6]],
            columns=TARGET_COLUMNS,
        )
        groups = pd.Series(["inside", "outside", "inside", "inside"])
        result = experiment.coverage_metrics(actual, predicted, groups)
        np.testing.assert_allclose(result["MAE"].loc["inside"], [4, 4])
        np.testing.assert_allclose(result["NMAE (%)"].loc["inside"], 1200 / 111)
        np.testing.assert_allclose(result["MdAPE (%)"].loc["inside"], 10)
        np.testing.assert_allclose(result.loc["outside"], 0)
        with self.assertRaises(ValueError):
            experiment.coverage_metrics(actual, predicted, groups.iloc[::-1])
        with self.assertRaises(ValueError):
            experiment.coverage_metrics(actual * 0, predicted, groups)
