"""Closed-form mechanics calculations for uniform beams."""

from ._validation import require_position
from .geometry import Beam
from .material import Material


def deflection(
    beam: Beam,
    material: Material,
    force_n: float,
    x: float,
) -> float:
    """Return deflection in meters at x meters from the fixed end under a tip load."""
    require_position(x, beam.length)

    rigidity = material.youngs_modulus * beam.cross_section.inertia
    return force_n * x**2 * (3 * beam.length - x) / (6 * rigidity)


def tip_deflection(
    beam: Beam,
    material: Material,
    force_n: float,
) -> float:
    """Return deflection in meters at the tip under a tip load."""
    return deflection(beam, material, force_n, beam.length)


def bending_moment(beam: Beam, force_n: float, x: float) -> float:
    """Return moment in N·m at x from the fixed end, positive for a downward tip load."""
    require_position(x, beam.length)
    return force_n * (beam.length - x)


def bending_stress(beam: Beam, force_n: float, x: float) -> float:
    """Return top-fiber bending stress in Pa at x, positive in tension."""
    moment = bending_moment(beam, force_n, x)
    section = beam.cross_section
    return moment * section.top_fiber_distance / section.inertia
