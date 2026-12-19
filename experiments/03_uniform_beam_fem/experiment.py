"""Repeat the uniform cantilever comparison with finite elements."""

from tabulate import tabulate

from beam_design import analytical
from beam_design.fem import bending_stress, make_basis, make_mesh, solve_cantilever
from beam_design.geometry import Beam, Rectangle
from beam_design.loads import TipLoad
from beam_design.material import Material

MATERIAL = Material(youngs_modulus=70e9)
FORCE_N = 10.0
LOAD = TipLoad(FORCE_N)
WIDTH_M = 0.100
N_ELEMENTS = 1

ORIGINAL = Beam(0.300, Rectangle(WIDTH_M, 0.010))
DESIGNS = {
    "Original": ORIGINAL,
    "A": Beam(0.360, Rectangle(WIDTH_M, 0.010)),
    "B": Beam(0.360, Rectangle(WIDTH_M, 0.012)),
}


def solve_tip_and_root_stress(beam: Beam) -> tuple[float, float]:
    """Return FEM tip deflection (m) and peak root stress (Pa)."""
    solution = solve_cantilever(beam, MATERIAL, FORCE_N, N_ELEMENTS)
    basis = make_basis(make_mesh(beam, N_ELEMENTS))
    tip = solution[basis.nodal_dofs[0, -1]]
    root_stress = bending_stress(beam, MATERIAL, solution, N_ELEMENTS, x=0)
    return tip, root_stress


def main() -> None:
    rows = []
    relative_differences = []
    for name, beam in DESIGNS.items():
        section = beam.cross_section
        tip, stress = solve_tip_and_root_stress(beam)
        volume = beam.length * WIDTH_M * section.height
        relative_differences += [
            abs(tip / analytical.tip_deflection(beam, MATERIAL, LOAD) - 1),
            abs(stress / analytical.bending_stress(beam, LOAD, x=0) - 1),
        ]
        rows.append(
            {
                "Design": name,
                "L (mm)": beam.length * 1000,
                "h (mm)": section.height * 1000,
                "Tip (mm)": tip * 1000,
                "Root (MPa)": stress / 1e6,
                "Volume (cm³)": volume * 1e6,
            }
        )

    print(
        tabulate(
            rows,
            headers="keys",
            tablefmt="rounded_outline",
            floatfmt=("", "g", "g", ".6f", ".3f", "g"),
        )
    )
    print(
        "The largest relative difference from the closed-form tip deflection "
        f"and root stress is {max(relative_differences):.3e}."
    )


if __name__ == "__main__":
    main()
