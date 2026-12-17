"""Closed-form mechanics calculations for uniform beams."""

from .geometry import Beam
from .material import Material


def deflection(
    beam: Beam,
    material: Material,
    force_n: float,
    x: float,
) -> float:
    """Return deflection in meters at x meters from the fixed end under a tip load."""
    if not 0 <= x <= beam.length:
        raise ValueError(f"x must be between 0 and {beam.length} meters, inclusive")

    rigidity = material.youngs_modulus * beam.cross_section.inertia
    return force_n * x**2 * (3 * beam.length - x) / (6 * rigidity)


def tip_deflection(
    beam: Beam,
    material: Material,
    force_n: float,
) -> float:
    """Return deflection in meters at the tip under a tip load."""
    return deflection(beam, material, force_n, beam.length)
