"""When does peak bending stress leave the root of a tapered rectangular beam?

With M = F (L - x), y = h / 2 and I = b h**3 / 12, the stress along a beam whose
width and height both taper is

    sigma(x) = M y / I = 6 F (L - x) / (b(x) h(x)**2).

Width and height taper linearly from the root (t = x / L = 0) to the tip
(t = 1), with tip-to-root ratios r_b and r_h. Writing a = 1 - r_b and
c = 1 - r_h, so b(t) = b_root (1 - a t) and h(t) = h_root (1 - c t),

    sigma(t) = 6 F L (1 - t) / (b_root h_root**2 (1 - a t) (1 - c t)**2).

Moving out from the root, the moment F L (1 - t) falls at relative rate 1, while
the section modulus b h**2 / 6 falls at relative rate a + 2 c, since h is
squared. Stress rises off the root only if the section weakens faster than the
moment drops: a + 2 c > 1, which rearranges to r_b + 2 r_h < 2. With the width
fixed (r_b = 1) that is r_h < 0.5: halving the height quarters the section
modulus, exactly cancelling the halved moment. With equal ratios r_b = r_h = r,
the whole section scales by r and the section modulus falls as its cube, so the
condition 3 r < 2 becomes r < 2/3, the same threshold as a solid circle.

The root slope alone doesn't rule out a peak further out, so the full argument:
d ln(sigma) / dt = -1 / (1 - t) + a / (1 - a t) + 2 c / (1 - c t) has the sign of

    Q(t) = 2 a c t**2 - c (1 + 3 a) t + (a + 2 c - 1),

because the denominators are positive on [0, 1). Q(1) = -r_b r_h < 0, and Q is
convex since 2 a c >= 0. So if Q(0) <= 0, Q stays negative on (0, 1], stress only
falls, and the peak is at the root, including on the boundary r_b + 2 r_h = 2
where the root slope is zero. If Q(0) > 0, stress rises and then falls, peaking
at the one zero of Q in (0, 1).
"""

from math import sqrt

import numpy as np
from tabulate import tabulate

from beam_design import analytical
from beam_design.fem import bending_stress, solve_cantilever
from beam_design.geometry import Rectangle, TaperedBeam
from beam_design.loads import TipLoad
from beam_design.material import Material

MATERIAL = Material(youngs_modulus=70e9)
FORCE_N = 10.0
LOAD = TipLoad(FORCE_N)
LENGTH_M = 0.300
ROOT = Rectangle(width=0.020, height=0.040)
N_ELEMENTS = 32
FEM_SAMPLES = 640
# The boundary rows put the peak within float rounding of the root.
ROOT_TOLERANCE_M = 1e-4
# Each row sets r_b + 2 r_h = 2 + offset, so negative offsets should leave the root.
OFFSETS = (0.1, 0.02, 0.0, -0.02, -0.1)
# Rows are (offset, r_b, r_h).
PARTS = {
    "Height only": [(d, 1.0, (1 + d) / 2) for d in OFFSETS],
    "Width and height": [
        (d, r_b, (2 + d - r_b) / 2) for r_b in (0.8, 0.5, 0.2) for d in OFFSETS
    ],
    "Equal ratios": [(d, (2 + d) / 3, (2 + d) / 3) for d in OFFSETS],
}


def predicted_peak_t(r_b: float, r_h: float) -> float:
    """Return the peak location as a fraction of the span, from the zero of Q."""
    a, c = 1 - r_b, 1 - r_h
    q0 = a + 2 * c - 1
    if q0 <= 0:
        return 0.0
    if a == 0:
        return q0 / c
    linear = c * (1 + 3 * a)
    # Q(0) > 0 > Q(1), so the zero in (0, 1) is the smaller root.
    return (linear - sqrt(linear**2 - 8 * a * c * q0)) / (4 * a * c)


def fem_peak(beam: TaperedBeam) -> tuple[float, float]:
    """Return (x, stress) of the largest sampled FEM stress magnitude."""
    solution = solve_cantilever(beam, MATERIAL, FORCE_N, N_ELEMENTS)
    xs = np.linspace(0, LENGTH_M, FEM_SAMPLES + 1)
    stresses = [bending_stress(beam, MATERIAL, solution, N_ELEMENTS, x) for x in xs]
    i = int(np.argmax(np.abs(stresses)))
    return float(xs[i]), stresses[i]


def main() -> None:
    mismatches = 0
    for part, cases in PARTS.items():
        rows = []
        for offset, r_b, r_h in cases:
            tip = Rectangle(r_b * ROOT.width, r_h * ROOT.height)
            beam = TaperedBeam(LENGTH_M, ROOT, tip)
            peak_x, peak = analytical.peak_bending_stress(beam, LOAD)
            fem_x, fem_stress = fem_peak(beam)
            root = analytical.bending_stress(beam, LOAD, 0)
            expected = offset < 0
            leaves = peak_x > ROOT_TOLERANCE_M
            fem_leaves = fem_x > ROOT_TOLERANCE_M
            mismatches += (leaves != expected) + (fem_leaves != expected)
            rows.append(
                {
                    "r_b": r_b,
                    "r_h": r_h,
                    "r_b + 2 r_h": r_b + 2 * r_h,
                    "I tip / root": tip.inertia / ROOT.inertia,
                    "Predicted x (mm)": predicted_peak_t(r_b, r_h) * LENGTH_M * 1e3,
                    "Peak x (mm)": peak_x * 1e3,
                    "FEM peak x (mm)": fem_x * 1e3,
                    "Peak / root": peak / root,
                    "FEM vs analytical": fem_stress / peak - 1,
                    "Leaves root": "yes" if leaves else "no",
                }
            )
        print(part)
        print(
            tabulate(
                rows,
                headers="keys",
                tablefmt="rounded_outline",
                floatfmt=(
                    ".3f",
                    ".3f",
                    ".2f",
                    ".3f",
                    ".1f",
                    ".1f",
                    ".1f",
                    ".4f",
                    ".1e",
                ),
            )
        )
    print(f"Rows where analytical or FEM disagree with r_b + 2 r_h < 2: {mismatches}")


if __name__ == "__main__":
    main()
