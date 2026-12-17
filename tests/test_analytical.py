import unittest

from beam_design.analytical import deflection, tip_deflection
from beam_design.geometry import Beam, Circle, Rectangle
from beam_design.material import Material


class AnalyticalTests(unittest.TestCase):
    def setUp(self):
        self.beam = Beam(length=0.30, cross_section=Rectangle(width=0.1, height=0.01))
        self.material = Material(youngs_modulus=70e9)

    def test_fixed_end(self):
        self.assertEqual(deflection(self.beam, self.material, force_n=10, x=0), 0)

    def test_midpoint(self):
        result = deflection(self.beam, self.material, force_n=10, x=0.15)
        self.assertAlmostEqual(result, 0.000048214, delta=1e-9)

    def test_free_end(self):
        result = deflection(self.beam, self.material, force_n=10, x=self.beam.length)
        self.assertAlmostEqual(result, 0.000154286, delta=1e-9)
        self.assertEqual(tip_deflection(self.beam, self.material, force_n=10), result)

    def test_zero_force(self):
        for x in (0, self.beam.length / 2, self.beam.length):
            with self.subTest(x=x):
                self.assertEqual(
                    deflection(self.beam, self.material, force_n=0, x=x), 0
                )

    def test_rectangular_tip_deflection_scaling(self):
        baseline = tip_deflection(self.beam, self.material, force_n=10)
        cases = [
            ("double length", Beam(0.60, self.beam.cross_section), 8),
            ("double width", Beam(0.30, Rectangle(width=0.2, height=0.01)), 1 / 2),
            ("double height", Beam(0.30, Rectangle(width=0.1, height=0.02)), 1 / 8),
        ]
        for change, beam, factor in cases:
            with self.subTest(change=change):
                result = tip_deflection(beam, self.material, force_n=10)
                self.assertAlmostEqual(result / baseline, factor)

    def test_doubling_diameter_reduces_tip_deflection_sixteenfold(self):
        original = Beam(0.30, Circle(diameter=0.01))
        larger = Beam(0.30, Circle(diameter=0.02))
        baseline = tip_deflection(original, self.material, force_n=10)
        result = tip_deflection(larger, self.material, force_n=10)
        self.assertAlmostEqual(result / baseline, 1 / 16)

    def test_deflection_outside_beam(self):
        for x in (-0.001, self.beam.length + 0.001):
            with self.subTest(x=x), self.assertRaises(ValueError):
                deflection(self.beam, self.material, force_n=10, x=x)
