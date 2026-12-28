import unittest
from importlib import import_module

import numpy as np

from beam_design.dataset.sections import sample_sections, stratified_splits

experiment = import_module("experiments.22_section_features.experiment")


class SectionFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train, validation, _ = stratified_splits(sample_sections(50))
        cls.training = experiment.prepare(train)
        cls.validation = experiment.prepare(validation)

    def test_circle_uses_diameter_for_both_dimensions(self):
        rows = self.training
        self.assertEqual(
            rows.section.value_counts().to_dict(), {"Rectangle": 35, "Circle": 35}
        )
        circle = rows.section == "Circle"
        np.testing.assert_array_equal(rows.is_circle, circle.astype(int))
        for column in ("width_m", "height_m"):
            np.testing.assert_array_equal(
                rows.loc[circle, column], rows.loc[circle, "diameter_m"]
            )

    def test_shape_offset_and_validation_errors(self):
        weights, metrics = experiment.compare(self.training, self.validation)
        np.testing.assert_allclose(
            weights.loc[("Dimensions + shape", "is_circle")], np.log(16 / (3 * np.pi))
        )
        for section in ("Rectangle", "Circle"):
            relative = metrics["Max relative error"].loc[section]
            for model in ("Section properties", "Dimensions + shape"):
                self.assertLess(relative.loc[model].max(), 1e-10)
            self.assertGreater(relative.loc["Dimensions"].min(), 0.1)
