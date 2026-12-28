import math
import unittest

from beam_design.geometry import (
    Beam,
    CChannel,
    Circle,
    HollowCircle,
    HollowRectangle,
    IBeam,
    LSection,
    Rectangle,
    TaperedBeam,
    TSection,
    UChannel,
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
            Beam(length=0.30, cross_section=None)  # ty: ignore[invalid-argument-type]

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

    def test_flanged_sections(self):
        # Both sections remove the same area beside the web, so I matches.
        outer = Rectangle(width=0.1, height=0.02)
        gaps = Rectangle(width=0.096, height=0.016)
        for section_type in (IBeam, CChannel):
            with self.subTest(section_type=section_type):
                section = section_type(
                    flange_width=0.1,
                    height=0.02,
                    flange_thickness=0.002,
                    web_thickness=0.004,
                )
                self.assertAlmostEqual(
                    section.inertia, outer.inertia - gaps.inertia, delta=1e-17
                )
                self.assertIs(Beam(0.30, section).cross_section, section)

    def test_invalid_flanged_dimensions(self):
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
        for section_type in (IBeam, CChannel):
            for change, name in cases:
                with (
                    self.subTest(section_type=section_type, change=change),
                    self.assertRaisesRegex(ValueError, name),
                ):
                    section_type(**(dimensions | change))

    def test_symmetric_sections_neutral_axis_at_mid_height(self):
        for section in (
            Rectangle(0.1, 0.01),
            Circle(0.02),
            HollowCircle(0.02, 0.01),
            HollowRectangle(0.1, 0.02, 0.002),
            IBeam(0.1, 0.02, 0.002, 0.004),
            CChannel(0.1, 0.02, 0.002, 0.004),
        ):
            with self.subTest(section=section):
                self.assertEqual(section.top_fiber_distance, section.height / 2)
                self.assertEqual(section.bottom_fiber_distance, section.height / 2)
                self.assertEqual(section.extreme_fiber_offset, section.height / 2)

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
            section.extreme_fiber_offset, -(h - neutral_axis), delta=1e-15
        )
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

    def test_l_section(self):
        b, h, t = 0.05, 0.08, 0.005
        section = LSection(width=b, height=h, thickness=t)
        # Moments of area about the top edge, then shift to the neutral axis.
        area = t * h + (b - t) * t
        neutral_axis = (t * h**2 / 2 + (b - t) * t * (h - t / 2)) / area
        inertia_about_top = (t * h**3 + (b - t) * (h**3 - (h - t) ** 3)) / 3
        self.assertAlmostEqual(section.top_fiber_distance, neutral_axis, delta=1e-15)
        self.assertGreater(section.top_fiber_distance, h / 2)
        self.assertEqual(section.extreme_fiber_offset, section.top_fiber_distance)
        self.assertAlmostEqual(
            section.inertia, inertia_about_top - area * neutral_axis**2, delta=1e-17
        )
        self.assertIs(Beam(0.30, section).cross_section, section)

    def test_invalid_l_section_dimensions(self):
        for width, height, thickness in [
            (0, 0.08, 0.005),
            (0.05, math.nan, 0.005),
            (0.05, 0.08, -0.005),
            (0.05, 0.08, 0.05),
            (0.05, 0.004, 0.005),
        ]:
            with (
                self.subTest(width=width, height=height, thickness=thickness),
                self.assertRaises(ValueError),
            ):
                LSection(width, height, thickness)

    def test_u_channel(self):
        b, h, t = 0.06, 0.04, 0.004
        section = UChannel(width=b, height=h, thickness=t)
        # Moments of area about the top edge, then shift to the neutral axis.
        wall_height = h - t
        area = b * t + 2 * t * wall_height
        neutral_axis = (b * t * (h - t / 2) + t * wall_height**2) / area
        inertia_about_top = (b * (h**3 - wall_height**3) + 2 * t * wall_height**3) / 3
        self.assertAlmostEqual(section.top_fiber_distance, neutral_axis, delta=1e-15)
        self.assertGreater(section.top_fiber_distance, h / 2)
        self.assertEqual(section.extreme_fiber_offset, section.top_fiber_distance)
        self.assertAlmostEqual(
            section.inertia, inertia_about_top - area * neutral_axis**2, delta=1e-17
        )
        self.assertIs(Beam(0.30, section).cross_section, section)

    def test_invalid_u_channel_dimensions(self):
        for width, height, thickness in [
            (0, 0.04, 0.004),
            (0.06, math.inf, 0.004),
            (0.06, 0.04, math.nan),
            (0.008, 0.04, 0.004),
            (0.06, 0.004, 0.004),
        ]:
            with (
                self.subTest(width=width, height=height, thickness=thickness),
                self.assertRaises(ValueError),
            ):
                UChannel(width, height, thickness)


class TaperedBeamTests(unittest.TestCase):
    def setUp(self):
        self.root = Rectangle(width=0.020, height=0.040)
        self.tip = Rectangle(width=0.010, height=0.020)
        self.beam = TaperedBeam(0.30, self.root, self.tip)

    def test_ends_match_given_sections(self):
        self.assertEqual(self.beam.section_at(0), self.root)
        self.assertEqual(self.beam.section_at(0.30), self.tip)

    def test_dimensions_change_linearly(self):
        middle = self.beam.section_at(0.15)
        assert isinstance(middle, Rectangle)
        self.assertAlmostEqual(middle.width, 0.015)
        self.assertAlmostEqual(middle.height, 0.030)
        quarter = self.beam.section_at(0.075)
        self.assertAlmostEqual(quarter.height, 0.035)

    def test_inertia_is_not_linear(self):
        middle = self.beam.section_at(0.15).inertia
        average = (self.root.inertia + self.tip.inertia) / 2
        self.assertLess(middle, average)

    def test_composite_section(self):
        beam = TaperedBeam(
            0.30,
            TSection(0.10, 0.040, 0.004, 0.006),
            TSection(0.06, 0.020, 0.002, 0.004),
        )
        middle = beam.section_at(0.15)
        self.assertIsInstance(middle, TSection)
        self.assertEqual(middle, TSection(0.08, 0.030, 0.003, 0.005))
        self.assertLess(beam.section_at(0.30).inertia, middle.inertia)

    def test_root_must_be_larger(self):
        for root, tip in [(self.root, self.root), (self.tip, self.root)]:
            with (
                self.subTest(root=root, tip=tip),
                self.assertRaisesRegex(ValueError, "larger inertia"),
            ):
                TaperedBeam(0.30, root, tip)

    def test_sections_must_match_type(self):
        with self.assertRaisesRegex(TypeError, "same type"):
            TaperedBeam(0.30, self.root, Circle(0.01))

    def test_invalid_arguments(self):
        with self.assertRaisesRegex(TypeError, "tip_section"):
            TaperedBeam(0.30, self.root, None)  # ty: ignore[invalid-argument-type]
        with self.assertRaisesRegex(ValueError, "length"):
            TaperedBeam(0, self.root, self.tip)

    def test_position_outside_span(self):
        for x in (-0.01, 0.31):
            with self.subTest(x=x), self.assertRaisesRegex(ValueError, "x must be"):
                self.beam.section_at(x)

    def test_uniform_beam_section_at(self):
        beam = Beam(0.30, self.root)
        self.assertIs(beam.section_at(0.15), self.root)
