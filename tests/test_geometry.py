import math
import unittest

from beam_design.geometry import (
    Beam,
    Circle,
    HollowCircle,
    HollowRectangle,
    IBeam,
    Rectangle,
    TSection,
)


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

    def test_hollow_rectangle(self):
        section = HollowRectangle(width=0.1, height=0.02, wall_thickness=0.002)
        outer = Rectangle(width=0.1, height=0.02)
        inner = Rectangle(width=0.096, height=0.016)
        self.assertAlmostEqual(
            section.inertia, outer.inertia - inner.inertia, delta=1e-17
        )
        self.assertIs(Beam(0.30, section).cross_section, section)

    def test_invalid_hollow_rectangle_dimensions(self):
        for width, height, wall in [
            (0, 0.02, 0.002),
            (0.1, math.nan, 0.002),
            (0.1, 0.02, -0.002),
            (0.1, 0.02, 0.01),
            (0.004, 0.02, 0.002),
        ]:
            with (
                self.subTest(width=width, height=height, wall=wall),
                self.assertRaises(ValueError),
            ):
                HollowRectangle(width, height, wall)

    def test_i_beam(self):
        section = IBeam(
            flange_width=0.1, height=0.02, flange_thickness=0.002, web_thickness=0.004
        )
        outer = Rectangle(width=0.1, height=0.02)
        gaps = Rectangle(width=0.096, height=0.016)
        self.assertAlmostEqual(
            section.inertia, outer.inertia - gaps.inertia, delta=1e-17
        )
        self.assertIs(Beam(0.30, section).cross_section, section)

    def test_invalid_i_beam_dimensions(self):
        cases = [
            ({"flange_width": 0}, "flange_width"),
            ({"height": -1}, "height"),
            ({"flange_thickness": math.nan}, "flange_thickness"),
            ({"web_thickness": math.inf}, "web_thickness"),
            ({"flange_thickness": 0.01}, "flange_thickness"),
            ({"web_thickness": 0.1}, "web_thickness"),
        ]
        dimensions = {
            "flange_width": 0.1,
            "height": 0.02,
            "flange_thickness": 0.002,
            "web_thickness": 0.004,
        }
        for change, name in cases:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, name):
                IBeam(**(dimensions | change))

    def test_symmetric_sections_neutral_axis_at_mid_height(self):
        for section in (
            Rectangle(0.1, 0.01),
            Circle(0.02),
            HollowCircle(0.02, 0.01),
            HollowRectangle(0.1, 0.02, 0.002),
            IBeam(0.1, 0.02, 0.002, 0.004),
        ):
            with self.subTest(section=section):
                self.assertEqual(section.top_fiber_distance, section.height / 2)

    def test_t_section(self):
        b, h, tf, tw = 0.1, 0.02, 0.002, 0.004
        section = TSection(
            flange_width=b, height=h, flange_thickness=tf, web_thickness=tw
        )
        # Moments of area about the top edge, then shift to the neutral axis.
        area = b * tf + tw * (h - tf)
        neutral_axis = (b * tf**2 + tw * (h**2 - tf**2)) / (2 * area)
        inertia_about_top = (b * tf**3 + tw * (h**3 - tf**3)) / 3
        self.assertAlmostEqual(section.top_fiber_distance, neutral_axis, delta=1e-15)
        self.assertLess(section.top_fiber_distance, h / 2)
        self.assertAlmostEqual(
            section.inertia, inertia_about_top - area * neutral_axis**2, delta=1e-17
        )
        self.assertIs(Beam(0.30, section).cross_section, section)

    def test_invalid_t_section_dimensions(self):
        cases = [
            ({"flange_width": 0}, "flange_width"),
            ({"height": math.nan}, "height"),
            ({"flange_thickness": -1}, "flange_thickness"),
            ({"web_thickness": math.inf}, "web_thickness"),
            ({"flange_thickness": 0.02}, "flange_thickness"),
            ({"web_thickness": 0.1}, "web_thickness"),
        ]
        dimensions = {
            "flange_width": 0.1,
            "height": 0.02,
            "flange_thickness": 0.002,
            "web_thickness": 0.004,
        }
        for change, name in cases:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, name):
                TSection(**(dimensions | change))
