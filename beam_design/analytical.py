"""Euler-Bernoulli calculations for cantilever beams.

Moment comes from statics. Deflection integrates M / EI and peak stress is
searched along the span, both numerically with SciPy.
"""

from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from ._validation import require_position
from .geometry import Beam, TaperedBeam
from .loads import Load
from .material import Material

PEAK_SEARCH_SAMPLES = 100


def deflection(
    beam: Beam | TaperedBeam,
    material: Material,
    load: Load,
    x: float,
) -> float:
    """Return deflection in meters at x meters from the fixed end, positive downward."""
    require_position(x, beam.length)

    # Integrating u″ = M/EI twice with zero displacement and slope at the wall gives
    # u(x) = ∫ (x - s) M(s) / EI(s) ds from 0 to x.
    def integrand(s: float) -> float:
        rigidity = material.youngs_modulus * beam.section_at(s).inertia
        return (x - s) * bending_moment(beam, load, s) / rigidity

    return quad(integrand, 0, x, epsabs=0, epsrel=1e-12)[0]


def tip_deflection(
    beam: Beam | TaperedBeam,
    material: Material,
    load: Load,
) -> float:
    """Return deflection in meters at the tip, positive downward."""
    return deflection(beam, material, load, beam.length)


def bending_moment(beam: Beam | TaperedBeam, load: Load, x: float) -> float:
    """Return moment in N·m at x from the fixed end, positive for a downward load."""
    require_position(x, beam.length)
    return load.moment(beam.length, x)


def bending_stress(beam: Beam | TaperedBeam, load: Load, x: float) -> float:
    """Return peak bending stress in Pa at x, positive in tension.

    The peak is at the fiber farthest from the neutral axis.
    """
    moment = bending_moment(beam, load, x)
    section = beam.section_at(x)
    return moment * section.extreme_fiber_offset / section.inertia


def peak_bending_stress(beam: Beam | TaperedBeam, load: Load) -> tuple[float, float]:
    """Return (x in meters, stress in Pa) where the bending stress magnitude is largest.

    A uniform beam peaks at the wall, but a taper can move the peak along the span.
    """
    step = beam.length / PEAK_SEARCH_SAMPLES
    samples = [i * step for i in range(PEAK_SEARCH_SAMPLES)]
    samples.append(beam.length)  # Multiplying step by the count can overshoot the tip.
    best = max(samples, key=lambda x: abs(bending_stress(beam, load, x)))

    # Sampling brackets the peak; refine it between the neighboring samples.
    refined = minimize_scalar(
        lambda x: -abs(bending_stress(beam, load, x)),
        bounds=(max(best - step, 0), min(best + step, beam.length)),
        method="bounded",
        options={"xatol": 1e-12 * beam.length},
    ).x.item()
    x = max(best, refined, key=lambda x: abs(bending_stress(beam, load, x)))
    return x, bending_stress(beam, load, x)
