"""Where and how fast does FEM stress converge under a distributed load?

Under a tip load the exact moment F (L - x) is linear, and so is the curvature
u'' of a cubic Hermite element, so FEM stress is exact. Under a distributed load
the exact moment w (L - x)**2 / 2 is quadratic, but EI u'' is still linear in each
element. In 1D, Galerkin makes the FEM moment the least-squares linear fit to the
exact moment on each element. With s the position inside an element of length h
and xi = s / h, the leftover is the part of the parabola a line can't fit:

    M_exact - M_fem = (w / 2) (s**2 - h s + h**2 / 6).

Dividing the stress error by w h**2 / 12 * y / I gives

    (sigma_fem - sigma_exact) / (w h**2 / 12 * y / I) = -6 xi**2 + 6 xi - 1,

which is -1 at the nodes, +0.5 at element midpoints and 0 at the two Gauss points
xi = 1/2 -+ 1 / (2 sqrt(3)). The error is the same in every element because w is
constant, and it scales as h**2, so it should fall 4x per doubling of elements.
"""

import math
from itertools import pairwise

from tabulate import tabulate

from beam_design import analytical
from beam_design.fem import bending_stress, solve_cantilever, stress_profile
from beam_design.geometry import Beam, Rectangle
from beam_design.loads import DistributedLoad, TipLoad
from beam_design.material import Material

MATERIAL = Material(youngs_modulus=70e9)
FORCE_N = 10.0
BEAM = Beam(0.300, Rectangle(width=0.020, height=0.040))
TIP_LOAD = TipLoad(FORCE_N)
DISTRIBUTED_LOAD = DistributedLoad(FORCE_N / BEAM.length)
N_ELEMENTS = 4
GAUSS = 1 / (2 * math.sqrt(3))
POINTS = {
    "node": 0,
    "Gauss 1": 0.5 - GAUSS,
    "midpoint": 0.5,
    "Gauss 2": 0.5 + GAUSS,
}
MESHES = (2, 4, 8, 16, 32, 64)


def stress_error(load: TipLoad | DistributedLoad, n_elements: int, x: float) -> float:
    """Return FEM minus analytical stress in Pa at x."""
    solution = solve_cantilever(BEAM, MATERIAL, load, n_elements)
    fem = bending_stress(BEAM, MATERIAL, solution, n_elements, x)
    return fem - analytical.bending_stress(BEAM, load, x)


def error_scale(n_elements: int) -> float:
    """Return w h**2 / 12 * y / I in Pa, the predicted error magnitude at nodes."""
    h = BEAM.length / n_elements
    section = BEAM.cross_section
    return (
        DISTRIBUTED_LOAD.force_n_per_m
        * h**2
        / 12
        * section.extreme_fiber_offset
        / section.inertia
    )


def main() -> None:
    h = BEAM.length / N_ELEMENTS
    scale = error_scale(N_ELEMENTS)
    rows = []
    solution = solve_cantilever(BEAM, MATERIAL, DISTRIBUTED_LOAD, N_ELEMENTS)
    for element in range(N_ELEMENTS):
        row = {"Element": element + 1}
        positions = [(element + xi) * h for xi in POINTS.values()]
        stresses = stress_profile(BEAM, MATERIAL, solution, N_ELEMENTS, positions)
        for name, x, stress in zip(POINTS, positions, stresses, strict=True):
            row[name] = (
                stress - analytical.bending_stress(BEAM, DISTRIBUTED_LOAD, x)
            ) / scale
        rows.append(row)
    rows.append(
        {"Element": "predicted"}
        | {name: -6 * xi**2 + 6 * xi - 1 for name, xi in POINTS.items()}
    )
    print(
        f"Stress error / (w h² / 12 · y / I) inside each of {N_ELEMENTS} elements, "
        f"scale = {scale / 1e3:.3f} kPa:"
    )
    print(tabulate(rows, headers="keys", tablefmt="rounded_outline", floatfmt=".4f"))

    rows = []
    wall_stress = analytical.bending_stress(BEAM, DISTRIBUTED_LOAD, 0)
    wall_errors = [stress_error(DISTRIBUTED_LOAD, n, 0) for n in MESHES]
    ratios = [None] + [coarse / fine for coarse, fine in pairwise(wall_errors)]
    for n, error, ratio in zip(MESHES, wall_errors, ratios, strict=True):
        rows.append(
            {
                "Elements": n,
                "Wall error (kPa)": error / 1e3,
                "Error / prediction": error / error_scale(n),
                "Relative to wall stress": error / wall_stress,
                "Drop per doubling": ratio,
                "Tip-load wall error (Pa)": stress_error(TIP_LOAD, n, 0),
            }
        )
    print("\nWall stress error under mesh refinement:")
    print(
        tabulate(
            rows,
            headers="keys",
            tablefmt="rounded_outline",
            floatfmt=("", ".4f", ".6f", ".1e", ".3f", ".1e"),
            missingval="—",
        )
    )


if __name__ == "__main__":
    main()
