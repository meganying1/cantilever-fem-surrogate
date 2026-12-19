"""How does a distributed load change moment, stress and deflection?

A rectangular cantilever carries either a tip force F or a distributed load
w = F / L with the same total. With t = x / L, statics gives

    tip load:          M = F (L - x)        = F L (1 - t)
    distributed load:  M = w (L - x)**2 / 2 = F L (1 - t)**2 / 2,

since the load beyond x, w (L - x), acts at its midpoint. Their ratio is
(1 - t) / 2: half at the wall, where the distributed load's resultant acts at
L / 2 instead of L, falling to zero at the tip. Stress is M y / I with the same
section, so it follows the same ratio.

Tip deflection is F L**3 / (3 E I) for the tip load and w L**4 / (8 E I) =
F L**3 / (8 E I) for the distributed load, a ratio of 3/8. Load near the wall
bends a short lever arm, so it deflects the tip less than the same load at the end.
"""

from tabulate import tabulate

from beam_design import analytical
from beam_design.fem import make_basis, make_mesh, solve_cantilever
from beam_design.geometry import Beam, Rectangle
from beam_design.loads import DistributedLoad, TipLoad
from beam_design.material import Material

MATERIAL = Material(youngs_modulus=70e9)
FORCE_N = 10.0
BEAM = Beam(0.300, Rectangle(width=0.020, height=0.040))
TIP_LOAD = TipLoad(FORCE_N)
DISTRIBUTED_LOAD = DistributedLoad(FORCE_N / BEAM.length)
N_ELEMENTS = 16
POSITIONS = (0, 0.25, 0.5, 0.75)


def fem_tip(load: TipLoad | DistributedLoad) -> float:
    """Return the FEM tip deflection in meters."""
    solution = solve_cantilever(BEAM, MATERIAL, load, N_ELEMENTS)
    basis = make_basis(make_mesh(BEAM, N_ELEMENTS))
    return solution[basis.nodal_dofs[0, -1]]


def main() -> None:
    rows = []
    mismatches = []
    for t in POSITIONS:
        x = t * BEAM.length
        tip_moment = analytical.bending_moment(BEAM, TIP_LOAD, x)
        distributed_moment = analytical.bending_moment(BEAM, DISTRIBUTED_LOAD, x)
        stress_ratio = analytical.bending_stress(
            BEAM, DISTRIBUTED_LOAD, x
        ) / analytical.bending_stress(BEAM, TIP_LOAD, x)
        predicted = (1 - t) / 2
        mismatches += [
            distributed_moment / tip_moment - predicted,
            stress_ratio - predicted,
        ]
        rows.append(
            {
                "x / L": t,
                "Tip-load M (N·m)": tip_moment,
                "Distributed M (N·m)": distributed_moment,
                "Predicted (1 - t) / 2": predicted,
                "M ratio": distributed_moment / tip_moment,
                "Stress ratio": stress_ratio,
            }
        )
    print("Distributed / tip load along the span (analytical):")
    print(tabulate(rows, headers="keys", tablefmt="rounded_outline", floatfmt=".4f"))
    print(f"Largest difference from (1 - t) / 2: {max(map(abs, mismatches)):.1e}")
    print("At the tip both moments are zero.\n")

    rows = []
    for method, tip, distributed in [
        (
            "Analytical",
            analytical.tip_deflection(BEAM, MATERIAL, TIP_LOAD),
            analytical.tip_deflection(BEAM, MATERIAL, DISTRIBUTED_LOAD),
        ),
        (f"FEM ({N_ELEMENTS} elements)", fem_tip(TIP_LOAD), fem_tip(DISTRIBUTED_LOAD)),
    ]:
        rows.append(
            {
                "Method": method,
                "Tip-load tip (µm)": tip * 1e6,
                "Distributed tip (µm)": distributed * 1e6,
                "Ratio": distributed / tip,
                "Difference from 3/8": distributed / tip - 3 / 8,
            }
        )
    print("Tip deflection:")
    print(
        tabulate(
            rows,
            headers="keys",
            tablefmt="rounded_outline",
            floatfmt=("", ".4f", ".4f", ".6f", ".1e"),
        )
    )


if __name__ == "__main__":
    main()
