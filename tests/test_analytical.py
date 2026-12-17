import unittest

from beam_design.analytical import deflection
from beam_design.geometry import Beam, Rectangle
from beam_design.material import Material


class AnalyticalTests(unittest.TestCase):
    def test_deflection(self):
        beam = Beam(length=0.30, cross_section=Rectangle(width=0.1, height=0.01))
        material = Material(youngs_modulus=70e9)
        for x, expected in [(0, 0), (0.15, 0.000048214), (0.30, 0.000154286)]:
            with self.subTest(x=x):
                result = deflection(beam, material, force_n=10, x=x)
                self.assertAlmostEqual(result, expected, delta=1e-9)
