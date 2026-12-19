"""Compare rectangular and circular cantilevers with equal bending stiffness."""

from math import pi

from tabulate import tabulate

from beam_design.analytical import tip_deflection
from beam_design.fem import make_basis, make_mesh, solve_cantilever
from beam_design.geometry import Beam, Circle, HollowCircle, Rectangle
from beam_design.loads import TipLoad
from beam_design.material import Material

LENGTH_M = 0.300
MATERIAL = Material(youngs_modulus=70e9)
FORCE_N = 10.0
LOAD = TipLoad(FORCE_N)
N_ELEMENTS = 1
INNER_TO_OUTER_DIAMETER = 0.80


def main() -> None:
    rectangle = Rectangle(width=0.100, height=0.010)
    diameter_m = (64 * rectangle.inertia / pi) ** 0.25
    # With d_inner = ratio * d_outer, the hole removes ratio**4 of the inertia.
    ratio = INNER_TO_OUTER_DIAMETER
    outer_diameter_m = diameter_m / (1 - ratio**4) ** 0.25
    hollow_circle = HollowCircle(outer_diameter_m, ratio * outer_diameter_m)
    beams = (
        ("Rectangle", Beam(LENGTH_M, rectangle)),
        ("Solid circle", Beam(LENGTH_M, Circle(diameter_m))),
        ("Hollow circle", Beam(LENGTH_M, hollow_circle)),
    )

    # The beams use the same span and mesh, so the tip index is shared.
    basis = make_basis(make_mesh(beams[0][1], N_ELEMENTS))
    tip_dof = basis.nodal_dofs[0, -1]
    rows = []
    fem_tips_mm = []
    relative_differences = []
    for name, beam in beams:
        solution = solve_cantilever(beam, MATERIAL, FORCE_N, N_ELEMENTS)
        analytical_tip = tip_deflection(beam, MATERIAL, LOAD)
        relative_differences.append(abs(solution[tip_dof] / analytical_tip - 1))
        fem_tip_mm = solution[tip_dof] * 1000
        analytical_tip_mm = analytical_tip * 1000
        fem_tips_mm.append(fem_tip_mm)
        rows.append((name, beam.cross_section.inertia, fem_tip_mm, analytical_tip_mm))

    print(
        f"The {rectangle.width * 1000:g} × {rectangle.height * 1000:g} mm rectangle "
        f"matches a solid circle with diameter {diameter_m * 1000:.6f} mm."
    )
    print(
        f"The matching hollow circle has an outer diameter of "
        f"{hollow_circle.outer_diameter * 1000:.6f} mm and an inner diameter of "
        f"{hollow_circle.inner_diameter * 1000:.6f} mm."
    )
    print("Tip deflections are positive downward.")
    print(
        tabulate(
            rows,
            headers=("Section", "I (m⁴)", "FEM tip (mm)", "Analytical tip (mm)"),
            tablefmt="rounded_outline",
            floatfmt=("", ".9e", ".6f", ".6f"),
        )
    )
    spread_mm = max(fem_tips_mm) - min(fem_tips_mm)
    print(f"The largest difference between FEM tip deflections is {spread_mm:.3e} mm.")
    print(
        "The largest relative difference from the closed-form tip deflection "
        f"is {max(relative_differences):.3e}."
    )


if __name__ == "__main__":
    main()
