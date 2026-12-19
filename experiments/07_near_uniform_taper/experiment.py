"""Do tapered-beam calculations reduce to uniform-beam ones as the taper vanishes?"""

from dataclasses import astuple

from tabulate import tabulate

from beam_design import analytical
from beam_design.fem import bending_stress, make_basis, make_mesh, solve_cantilever
from beam_design.geometry import (
    Beam,
    CChannel,
    Circle,
    CrossSection,
    HollowCircle,
    HollowRectangle,
    IBeam,
    LSection,
    Rectangle,
    TaperedBeam,
    TSection,
    UChannel,
)
from beam_design.loads import TipLoad
from beam_design.material import Material

MATERIAL = Material(youngs_modulus=70e9)
FORCE_N = 10.0
LOAD = TipLoad(FORCE_N)
LENGTH_M = 0.300
N_ELEMENTS = 16
# The tip section is the root section with every dimension scaled by 1 - taper.
TAPERS = (1e-3, 1e-6, 1e-9, 1e-12)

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


def scaled(section: CrossSection, factor: float) -> CrossSection:
    return type(section)(*(factor * d for d in astuple(section)))


def results(beam: Beam | TaperedBeam) -> tuple[float, float, float, float]:
    """Return analytical tip, analytical peak stress, FEM tip and FEM peak stress."""
    x, stress = analytical.peak_bending_stress(beam, LOAD)
    solution = solve_cantilever(beam, MATERIAL, FORCE_N, N_ELEMENTS)
    fem_tip = solution[make_basis(make_mesh(beam, N_ELEMENTS)).nodal_dofs[0, -1]]
    return (
        analytical.tip_deflection(beam, MATERIAL, LOAD),
        stress,
        fem_tip,
        bending_stress(beam, MATERIAL, solution, N_ELEMENTS, x),
    )


def main() -> None:
    tip_rows, stress_rows = [], []
    for name, section in SECTIONS.items():
        uniform = results(Beam(LENGTH_M, section))
        tip_row = {"Section": name, "Tip (µm)": f"{uniform[0] * 1e6:.2f}"}
        stress_row = {"Section": name}
        for taper in TAPERS:
            beam = TaperedBeam(LENGTH_M, section, scaled(section, 1 - taper))
            tapered = results(beam)
            diff = [t / u - 1 for t, u in zip(tapered, uniform, strict=True)]
            tip_row[f"ε = {taper:.0e}"] = (
                f"{diff[0] / taper:.4f} / {diff[2] / taper:.4f}"
            )
            stress_row[f"ε = {taper:.0e}"] = f"{diff[1]:.1e} / {diff[3]:.1e}"
        tip_rows.append(tip_row)
        stress_rows.append(stress_row)

    print("Tip deflection change ÷ ε (analytical / FEM):")
    print(tabulate(tip_rows, headers="keys", tablefmt="rounded_outline"))
    print("\nPeak stress relative change (analytical / FEM):")
    print(tabulate(stress_rows, headers="keys", tablefmt="rounded_outline"))


if __name__ == "__main__":
    main()
