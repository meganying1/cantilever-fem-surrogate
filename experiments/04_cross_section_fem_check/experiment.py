"""Check the FEM solver against closed-form results for every cross-section type."""

from tabulate import tabulate

from beam_design import analytical
from beam_design.fem import bending_stress, make_basis, make_mesh, solve_cantilever
from beam_design.geometry import (
    Beam,
    CChannel,
    Circle,
    HollowCircle,
    HollowRectangle,
    IBeam,
    LSection,
    Rectangle,
    TSection,
    UChannel,
)
from beam_design.loads import TipLoad
from beam_design.material import Material

MATERIAL = Material(youngs_modulus=70e9)
FORCE_N = 10.0
LOAD = TipLoad(FORCE_N)
LENGTH_M = 0.300
N_ELEMENTS = 4
# The root, plus a point inside an element rather than on a node.
STRESS_POSITIONS_M = (0.0, LENGTH_M / 3)

SECTIONS = {
    "Rectangle": Rectangle(width=0.012, height=0.040),
    "Circle": Circle(diameter=0.0247),
    "Hollow circle": HollowCircle(outer_diameter=0.040, inner_diameter=0.0314),
    "Hollow rectangle": HollowRectangle(
        width=0.028, height=0.040, wall_thickness=0.004
    ),
    "I-beam": IBeam(
        flange_width=0.044, height=0.040, flange_thickness=0.004, web_thickness=0.004
    ),
    "C-channel": CChannel(
        flange_width=0.044, height=0.040, flange_thickness=0.004, web_thickness=0.004
    ),
    "T-section": TSection(
        flange_width=0.084, height=0.040, flange_thickness=0.004, web_thickness=0.004
    ),
    "L-section": LSection(width=0.084, height=0.040, thickness=0.004),
    "U-channel": UChannel(width=0.048, height=0.040, thickness=0.004),
}


def compare(beam: Beam) -> tuple[float, float, float]:
    """Return FEM tip deflection (m), FEM peak root stress (Pa), and the largest
    relative difference from the closed-form tip deflection and stresses."""
    solution = solve_cantilever(beam, MATERIAL, FORCE_N, N_ELEMENTS)
    basis = make_basis(make_mesh(beam, N_ELEMENTS))
    tip = solution[basis.nodal_dofs[0, -1]]
    differences = [abs(tip / analytical.tip_deflection(beam, MATERIAL, LOAD) - 1)]
    for x in STRESS_POSITIONS_M:
        stress = bending_stress(beam, MATERIAL, solution, N_ELEMENTS, x)
        differences.append(abs(stress / analytical.bending_stress(beam, LOAD, x) - 1))
    root_stress = bending_stress(beam, MATERIAL, solution, N_ELEMENTS, x=0)
    return tip, root_stress, max(differences)


def main() -> None:
    rows = []
    for name, section in SECTIONS.items():
        tip, root_stress, difference = compare(Beam(LENGTH_M, section))
        rows.append(
            {
                "Section": name,
                "c (mm)": section.top_fiber_distance * 1000,
                "I (cm⁴)": section.inertia * 1e8,
                "FEM tip (µm)": tip * 1e6,
                "FEM root (MPa)": root_stress / 1e6,
                "Max rel. diff.": difference,
            }
        )

    print(
        tabulate(
            rows,
            headers="keys",
            tablefmt="rounded_outline",
            floatfmt=("", ".1f", ".2f", ".2f", "+.3f", ".1e"),
        )
    )
    print(
        "The largest relative difference across all sections is "
        f"{max(row['Max rel. diff.'] for row in rows):.1e}."
    )


if __name__ == "__main__":
    main()
