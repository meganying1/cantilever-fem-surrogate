import math
import unittest

from beam_design.geometry import Beam, Circle, HollowCircle, Rectangle


class GeometryTests(unittest.TestCase):
    def test_invalid_dimensions(self):
        for value in (0, -1, math.inf, math.nan):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "width"):
                    Rectangle(width=value, height=0.01)
                with self.assertRaisesRegex(ValueError, "height"):
                    Rectangle(width=0.1, height=value)
                with self.assertRaisesRegex(ValueError, "diameter"):
                    Circle(diameter=value)
                with self.assertRaisesRegex(ValueError, "length"):
                    Beam(length=value, cross_section=Circle(0.02))

    def test_invalid_cross_section(self):
        with self.assertRaisesRegex(TypeError, "cross_section"):
            Beam(length=0.30, cross_section=None)

    def test_rectangular_beams(self):
        for length, height in [(0.30, 0.010), (0.36, 0.010), (0.36, 0.012)]:
            with self.subTest(length=length, height=height):
                section = Rectangle(width=0.1, height=height)
                beam = Beam(length=length, cross_section=section)
                self.assertIs(beam.cross_section, section)
                self.assertEqual(beam.cross_section.height, height)

    def test_rectangle_bends_about_horizontal_axis(self):
        section = Rectangle(width=0.1, height=0.01)
        self.assertAlmostEqual(section.inertia, 8.333333333e-9, delta=1e-17)

    def test_circle(self):
        section = Circle(diameter=0.02)
        self.assertEqual(section.height, section.diameter)
        self.assertAlmostEqual(section.inertia, math.pi * 2.5e-9, delta=1e-17)

    def test_hollow_circle(self):
        outer = Circle(diameter=0.02)
        inner = Circle(diameter=0.01)
        section = HollowCircle(outer.diameter, inner.diameter)
        self.assertEqual(section.height, outer.diameter)
        self.assertAlmostEqual(
            section.inertia, outer.inertia - inner.inertia, delta=1e-17
        )
        self.assertIs(Beam(0.30, section).cross_section, section)

    def test_invalid_hollow_circle_diameters(self):
        for outer, inner in [(0, 0.01), (0.02, 0), (0.02, 0.02), (0.02, 0.03)]:
            with (
                self.subTest(outer=outer, inner=inner),
                self.assertRaisesRegex(ValueError, "diameter"),
            ):
                HollowCircle(outer, inner)
