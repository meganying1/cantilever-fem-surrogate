"""Closed-form mechanics calculations for cantilever beams.

Tapered-beam deflection and peak stress are found numerically with SciPy.
"""

from ._validation import require_position
from .geometry import Beam, TaperedBeam
from .material import Material

PEAK_SEARCH_SAMPLES = 100


def deflection(
    beam: Beam | TaperedBeam,
    material: Material,
    force_n: float,
    x: float,
) -> float:
    """Return deflection in meters at x meters from the fixed end under a tip load."""
    require_position(x, beam.length)
    if isinstance(beam, Beam):
        rigidity = material.youngs_modulus * beam.cross_section.inertia
        return force_n * x**2 * (3 * beam.length - x) / (6 * rigidity)

    from scipy.integrate import quad

    # Integrating u″ = M/EI twice with zero displacement and slope at the wall gives
    # u(x) = ∫ (x - s) M(s) / EI(s) ds from 0 to x.
    def integrand(s: float) -> float:
        rigidity = material.youngs_modulus * beam.section_at(s).inertia
        return (x - s) * bending_moment(beam, force_n, s) / rigidity

    return quad(integrand, 0, x, epsabs=0, epsrel=1e-12)[0]


def tip_deflection(
    beam: Beam | TaperedBeam,
    material: Material,
    force_n: float,
) -> float:
    """Return deflection in meters at the tip under a tip load."""
    return deflection(beam, material, force_n, beam.length)


def bending_moment(beam: Beam | TaperedBeam, force_n: float, x: float) -> float:
    """Return moment in N·m at x from the fixed end, positive for a downward tip load."""
    require_position(x, beam.length)
    return force_n * (beam.length - x)


def bending_stress(beam: Beam | TaperedBeam, force_n: float, x: float) -> float:
    """Return peak bending stress in Pa at x, positive in tension.

    The peak is at the fiber farthest from the neutral axis.
    """
    moment = bending_moment(beam, force_n, x)
    section = beam.section_at(x)
    return moment * section.extreme_fiber_offset / section.inertia


def peak_bending_stress(
    beam: Beam | TaperedBeam, force_n: float
) -> tuple[float, float]:
    """Return (x in meters, stress in Pa) where the bending stress magnitude is largest.

    A uniform beam peaks at the wall, but a taper can move the peak along the span.
    """
    from scipy.optimize import minimize_scalar

    step = beam.length / PEAK_SEARCH_SAMPLES
    samples = [i * step for i in range(PEAK_SEARCH_SAMPLES + 1)]
    best = max(samples, key=lambda x: abs(bending_stress(beam, force_n, x)))

    # Sampling brackets the peak; refine it between the neighboring samples.
    refined = minimize_scalar(
        lambda x: -abs(bending_stress(beam, force_n, x)),
        bounds=(max(best - step, 0), min(best + step, beam.length)),
        method="bounded",
        options={"xatol": 1e-12 * beam.length},
    ).x.item()
    x = max(best, refined, key=lambda x: abs(bending_stress(beam, force_n, x)))
    return x, bending_stress(beam, force_n, x)
