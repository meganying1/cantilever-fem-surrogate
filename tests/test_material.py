import math
import unittest

from beam_design.material import Material


class MaterialTests(unittest.TestCase):
    def test_invalid_youngs_modulus(self):
        for value in (0, -1, math.inf, math.nan):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "youngs_modulus"),
            ):
                Material(youngs_modulus=value)
