import math
import unittest

from beam_design.analytical import (
    bending_moment,
    bending_stress,
    deflection,
    tip_deflection,
)
from beam_design.geometry import Beam, Circle, Rectangle
from beam_design.material import Material


class AnalyticalTests(unittest.TestCase):
    def setUp(self):
        self.beam = Beam(length=0.30, cross_section=Rectangle(width=0.1, height=0.01))
        self.material = Material(youngs_modulus=70e9)
        self.circle = Beam(length=0.30, cross_section=Circle(diameter=0.02))

    def test_fixed_end(self):
        for beam, stress in [(self.beam, 1.8e6), (self.circle, 12e6 / math.pi)]:
            with self.subTest(beam=beam):
                self.assertEqual(deflection(beam, self.material, force_n=10, x=0), 0)
                self.assertAlmostEqual(bending_moment(beam, 10, 0), 3)
                self.assertAlmostEqual(bending_stress(beam, 10, 0), stress)

    def test_fixed_end_zero_slope(self):
        for beam in (self.beam, self.circle):
            with self.subTest(beam=beam):
                # The four-point forward derivative is exact for cubic deflection.
                h = beam.length / 4
                y = [deflection(beam, self.material, 10, i * h) for i in range(4)]
                slope = (-11 * y[0] + 18 * y[1] - 9 * y[2] + 2 * y[3]) / (6 * h)
                self.assertAlmostEqual(slope, 0, delta=1e-12)

    def test_midpoint(self):
        result = deflection(self.beam, self.material, force_n=10, x=0.15)
        self.assertAlmostEqual(result, 0.000048214, delta=1e-9)
        self.assertAlmostEqual(bending_moment(self.beam, 10, 0.15), 1.5)
        self.assertAlmostEqual(bending_stress(self.beam, 10, 0.15), 0.9e6)

    def test_free_end(self):
        for beam in (self.beam, self.circle):
            with self.subTest(beam=beam):
                x = beam.length
                result = deflection(beam, self.material, force_n=10, x=x)
                rigidity = self.material.youngs_modulus * beam.cross_section.inertia
                self.assertAlmostEqual(result, 10 * x**3 / (3 * rigidity), delta=1e-12)
                self.assertEqual(
                    tip_deflection(beam, self.material, force_n=10), result
                )
                self.assertEqual(bending_moment(beam, 10, x), 0)
                self.assertEqual(bending_stress(beam, 10, x), 0)

    def test_free_end_shear_balances_tip_load(self):
        x = self.beam.length
        h = x / 100
        shear = (
            bending_moment(self.beam, 10, x) - bending_moment(self.beam, 10, x - h)
        ) / h
        self.assertAlmostEqual(shear, -10)

    def test_zero_force(self):
        for x in (0, self.beam.length / 2, self.beam.length):
            with self.subTest(x=x):
                self.assertEqual(
                    deflection(self.beam, self.material, force_n=0, x=x), 0
                )
                self.assertEqual(bending_moment(self.beam, 0, x), 0)
                self.assertEqual(bending_stress(self.beam, 0, x), 0)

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

    def test_circular_bending_stress(self):
        self.assertAlmostEqual(bending_stress(self.circle, -10, 0), -12e6 / math.pi)

    def test_bending_outside_beam(self):
        for calculate in (bending_moment, bending_stress):
            for x in (-0.001, self.beam.length + 0.001):
                with (
                    self.subTest(calculate=calculate, x=x),
                    self.assertRaises(ValueError),
                ):
                    calculate(self.beam, force_n=10, x=x)
