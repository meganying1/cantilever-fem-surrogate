import math
import unittest

from beam_design.analytical import (
    bending_moment,
    bending_stress,
    deflection,
    peak_bending_stress,
    tip_deflection,
)
from beam_design.geometry import Beam, Circle, Rectangle, TaperedBeam, TSection
from beam_design.loads import DistributedLoad, TipLoad
from beam_design.material import Material


class AnalyticalTests(unittest.TestCase):
    def setUp(self):
        self.beam = Beam(length=0.30, cross_section=Rectangle(width=0.1, height=0.01))
        self.material = Material(youngs_modulus=70e9)
        self.circle = Beam(length=0.30, cross_section=Circle(diameter=0.02))

    def test_fixed_end(self):
        for beam, stress in [(self.beam, 1.8e6), (self.circle, 12e6 / math.pi)]:
            with self.subTest(beam=beam):
                self.assertEqual(deflection(beam, self.material, TipLoad(10), x=0), 0)
                self.assertAlmostEqual(bending_moment(beam, TipLoad(10), 0), 3)
                self.assertAlmostEqual(bending_stress(beam, TipLoad(10), 0), stress)

    def test_fixed_end_zero_slope(self):
        for beam in (self.beam, self.circle):
            with self.subTest(beam=beam):
                # The four-point forward derivative is exact for cubic deflection.
                h = beam.length / 4
                y = [
                    deflection(beam, self.material, TipLoad(10), i * h)
                    for i in range(4)
                ]
                slope = (-11 * y[0] + 18 * y[1] - 9 * y[2] + 2 * y[3]) / (6 * h)
                self.assertAlmostEqual(slope, 0, delta=1e-12)

    def test_midpoint(self):
        result = deflection(self.beam, self.material, TipLoad(10), x=0.15)
        self.assertAlmostEqual(result, 0.000048214, delta=1e-9)
        self.assertAlmostEqual(bending_moment(self.beam, TipLoad(10), 0.15), 1.5)
        self.assertAlmostEqual(bending_stress(self.beam, TipLoad(10), 0.15), 0.9e6)

    def test_free_end(self):
        for beam in (self.beam, self.circle):
            with self.subTest(beam=beam):
                x = beam.length
                result = deflection(beam, self.material, TipLoad(10), x=x)
                rigidity = self.material.youngs_modulus * beam.cross_section.inertia
                self.assertAlmostEqual(result, 10 * x**3 / (3 * rigidity), delta=1e-12)
                self.assertEqual(
                    tip_deflection(beam, self.material, TipLoad(10)), result
                )
                self.assertEqual(bending_moment(beam, TipLoad(10), x), 0)
                self.assertEqual(bending_stress(beam, TipLoad(10), x), 0)

    def test_free_end_shear_balances_tip_load(self):
        x = self.beam.length
        h = x / 100
        shear = (
            bending_moment(self.beam, TipLoad(10), x)
            - bending_moment(self.beam, TipLoad(10), x - h)
        ) / h
        self.assertAlmostEqual(shear, -10)

    def test_zero_force(self):
        for x in (0, self.beam.length / 2, self.beam.length):
            with self.subTest(x=x):
                self.assertEqual(
                    deflection(self.beam, self.material, TipLoad(0), x=x), 0
                )
                self.assertEqual(bending_moment(self.beam, TipLoad(0), x), 0)
                self.assertEqual(bending_stress(self.beam, TipLoad(0), x), 0)

    def test_rectangular_tip_deflection_scaling(self):
        baseline = tip_deflection(self.beam, self.material, TipLoad(10))
        cases = [
            ("double length", Beam(0.60, self.beam.cross_section), 8),
            ("double width", Beam(0.30, Rectangle(width=0.2, height=0.01)), 1 / 2),
            ("double height", Beam(0.30, Rectangle(width=0.1, height=0.02)), 1 / 8),
        ]
        for change, beam, factor in cases:
            with self.subTest(change=change):
                result = tip_deflection(beam, self.material, TipLoad(10))
                self.assertAlmostEqual(result / baseline, factor)

    def test_doubling_diameter_reduces_tip_deflection_sixteenfold(self):
        original = Beam(0.30, Circle(diameter=0.01))
        larger = Beam(0.30, Circle(diameter=0.02))
        baseline = tip_deflection(original, self.material, TipLoad(10))
        result = tip_deflection(larger, self.material, TipLoad(10))
        self.assertAlmostEqual(result / baseline, 1 / 16)

    def test_position_outside_beam(self):
        tapered = TaperedBeam(
            0.30, Rectangle(width=0.020, height=0.040), Rectangle(0.020, 0.010)
        )
        for beam in (self.beam, tapered):
            for x in (-0.001, beam.length + 0.001):
                with (
                    self.subTest(beam=type(beam).__name__, fn="deflection", x=x),
                    self.assertRaises(ValueError),
                ):
                    deflection(beam, self.material, TipLoad(10), x=x)
                for calculate in (bending_moment, bending_stress):
                    with (
                        self.subTest(
                            beam=type(beam).__name__, fn=calculate.__name__, x=x
                        ),
                        self.assertRaises(ValueError),
                    ):
                        calculate(beam, TipLoad(10), x=x)

    def test_circular_bending_stress(self):
        self.assertAlmostEqual(
            bending_stress(self.circle, TipLoad(-10), 0), -12e6 / math.pi
        )

    def test_nonfinite_loads_rejected(self):
        for load_type in (TipLoad, DistributedLoad):
            for value in (math.nan, math.inf, -math.inf):
                with (
                    self.subTest(load_type=load_type, value=value),
                    self.assertRaises(ValueError),
                ):
                    load_type(value)


class TaperedAnalyticalTests(unittest.TestCase):
    def setUp(self):
        self.material = Material(youngs_modulus=70e9)
        self.root = Rectangle(width=0.020, height=0.040)
        self.tip = Rectangle(width=0.020, height=0.010)
        self.beam = TaperedBeam(0.30, self.root, self.tip)

    def test_width_taper_matches_closed_form(self):
        # With constant height, I falls linearly: I(s) = I0 (1 - beta s / L).
        # Substituting w = 1 - beta s / L into the deflection integral gives
        # F L^3 / (E I0 beta^3) [w^2 / 2 + 2 k w + k^2 ln w], k = beta - 1,
        # evaluated from w = 1 - beta to 1.
        root, tip = Rectangle(0.030, 0.020), Rectangle(0.010, 0.020)
        beam = TaperedBeam(0.30, root, tip)
        beta = 1 - tip.width / root.width
        k = beta - 1

        def antiderivative(w):
            return w**2 / 2 + 2 * k * w + k**2 * math.log(w)

        scale = 10 * beam.length**3 / (self.material.youngs_modulus * root.inertia)
        expected = scale * (antiderivative(1) - antiderivative(1 - beta)) / beta**3
        actual = tip_deflection(beam, self.material, TipLoad(10))
        self.assertAlmostEqual(actual / expected, 1, delta=1e-10)

    def test_between_uniform_root_and_tip(self):
        tapered = tip_deflection(self.beam, self.material, TipLoad(10))
        stiffest = tip_deflection(Beam(0.30, self.root), self.material, TipLoad(10))
        softest = tip_deflection(Beam(0.30, self.tip), self.material, TipLoad(10))
        self.assertLess(stiffest, tapered)
        self.assertLess(tapered, softest)

    def test_fixed_end(self):
        self.assertEqual(deflection(self.beam, self.material, TipLoad(10), 0), 0)

    def test_stress_uses_local_section(self):
        beam = TaperedBeam(
            0.30,
            TSection(0.10, 0.040, 0.004, 0.006),
            TSection(0.06, 0.020, 0.002, 0.004),
        )
        for x in (0, 0.1, 0.25):
            with self.subTest(x=x):
                section = beam.section_at(x)
                expected = (
                    bending_moment(beam, TipLoad(10), x)
                    * section.extreme_fiber_offset
                    / section.inertia
                )
                self.assertAlmostEqual(bending_stress(beam, TipLoad(10), x), expected)

    def test_peak_stress_moves_along_span(self):
        # sigma is proportional to (1 - t) / (1 - 0.75 t)^2, which peaks at t = 2/3,
        # where h = 20 mm and M = 1 N·m.
        x, stress = peak_bending_stress(self.beam, TipLoad(10))
        self.assertAlmostEqual(x, 0.20, delta=1e-6)
        self.assertAlmostEqual(stress / (6 * 1.0 / (0.020 * 0.020**2)), 1, delta=1e-9)

    def test_peak_stress_matches_rectangle_formula(self):
        # Width b0 (1 - a t) and height h0 (1 - b t) with t = x / L give
        # sigma ~ (1 - t) / ((1 - a t) (1 - b t)^2). Setting d(ln sigma)/dt = 0:
        # 2 a b t^2 - b (1 + 3 a) t + (2 b + a - 1) = 0.
        cases = [
            (Rectangle(0.030, 0.040), Rectangle(0.015, 0.010)),
            (Rectangle(0.020, 0.040), Rectangle(0.010, 0.010)),
        ]
        for root, tip in cases:
            with self.subTest(root=root, tip=tip):
                a = 1 - tip.width / root.width
                b = 1 - tip.height / root.height
                quadratic = (2 * a * b, -b * (1 + 3 * a), 2 * b + a - 1)
                p, q, r = quadratic
                t = (-q - math.sqrt(q**2 - 4 * p * r)) / (2 * p)
                x, _ = peak_bending_stress(TaperedBeam(0.30, root, tip), TipLoad(10))
                self.assertAlmostEqual(x, 0.30 * t, delta=1e-6)

    def test_peak_stress_matches_circle_formula(self):
        # sigma ~ (1 - t) / (1 - b t)^3 peaks at t = (3 b - 1) / (2 b).
        beam = TaperedBeam(0.30, Circle(0.040), Circle(0.010))
        b = 0.75
        x, _ = peak_bending_stress(beam, TipLoad(10))
        self.assertAlmostEqual(x, 0.30 * (3 * b - 1) / (2 * b), delta=1e-6)

    def test_width_taper_peaks_at_wall(self):
        beam = TaperedBeam(0.30, Rectangle(0.040, 0.020), Rectangle(0.010, 0.020))
        x, _ = peak_bending_stress(beam, TipLoad(10))
        self.assertEqual(x, 0)

    def test_uniform_peak_at_wall(self):
        beam = Beam(0.30, self.root)
        x, stress = peak_bending_stress(beam, TipLoad(-10))
        self.assertEqual(x, 0)
        self.assertEqual(stress, bending_stress(beam, TipLoad(-10), 0))


class DistributedLoadTests(unittest.TestCase):
    def setUp(self):
        self.material = Material(youngs_modulus=70e9)
        self.beam = Beam(0.30, Rectangle(width=0.020, height=0.040))
        self.rigidity = self.material.youngs_modulus * self.beam.cross_section.inertia
        self.load = DistributedLoad(100)

    def test_moment(self):
        # The load beyond x, w (L - x), acts at its midpoint.
        for x, expected in [(0, 4.5), (0.15, 1.125), (0.30, 0)]:
            with self.subTest(x=x):
                self.assertAlmostEqual(
                    bending_moment(self.beam, self.load, x), expected
                )

    def test_wall_shear_balances_total_load(self):
        # dM/dx = -w (L - x), so the wall carries the whole load w L = 30 N. The
        # forward difference is off by w h / 2.
        h = 1e-6
        shear = (
            bending_moment(self.beam, self.load, h)
            - bending_moment(self.beam, self.load, 0)
        ) / h
        self.assertAlmostEqual(shear, -30, delta=1e-3)

    def test_matches_closed_form(self):
        # Integrating u'' = M / EI twice with zero displacement and slope at the wall.
        for x in (0.1, 0.2, 0.3):
            with self.subTest(x=x):
                expected = (
                    100
                    * x**2
                    * (6 * 0.30**2 - 4 * 0.30 * x + x**2)
                    / (24 * self.rigidity)
                )
                result = deflection(self.beam, self.material, self.load, x)
                self.assertAlmostEqual(result / expected, 1, delta=1e-12)
        self.assertAlmostEqual(
            tip_deflection(self.beam, self.material, self.load)
            / (100 * 0.30**4 / (8 * self.rigidity)),
            1,
            delta=1e-12,
        )

    def test_tapered_between_uniform_root_and_tip(self):
        tip = Rectangle(width=0.020, height=0.010)
        beam = TaperedBeam(0.30, self.beam.cross_section, tip)
        tapered = tip_deflection(beam, self.material, self.load)
        stiffest = tip_deflection(self.beam, self.material, self.load)
        softest = tip_deflection(Beam(0.30, tip), self.material, self.load)
        self.assertLess(stiffest, tapered)
        self.assertLess(tapered, softest)

    def test_height_taper_peaks_at_wall(self):
        # Stress goes as (1 - t)^2 / (1 - c t)^2, which only falls for c < 1. The
        # same taper under a tip load peaks at 2L/3.
        beam = TaperedBeam(0.30, Rectangle(0.020, 0.040), Rectangle(0.020, 0.010))
        x, _ = peak_bending_stress(beam, self.load)
        self.assertEqual(x, 0)
