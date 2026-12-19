"""Where does peak stress occur when a beam tapers in only width or only height?"""

from dataclasses import replace

from tabulate import tabulate

from beam_design import analytical
from beam_design.fem import bending_stress, solve_cantilever
from beam_design.geometry import (
    Beam,
    CChannel,
    CrossSection,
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
N_ELEMENTS = 32
TIP_TO_ROOT_RATIO = 0.4

# Circles are left out because their width and height can't change separately.
SECTIONS = {
    "Rectangle": Rectangle(width=0.012, height=0.040),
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


def tapered_tip(section: CrossSection, direction: str) -> CrossSection:
    """Scale only the overall width or height; wall thicknesses stay fixed."""
    name = "height"
    if direction == "width":
        name = "flange_width" if hasattr(section, "flange_width") else "width"
    return replace(section, **{name: TIP_TO_ROOT_RATIO * getattr(section, name)})


def main() -> None:
    rows = []
    for name, section in SECTIONS.items():
        uniform_root = analytical.bending_stress(Beam(LENGTH_M, section), LOAD, 0)
        for direction in ("width", "height"):
            beam = TaperedBeam(LENGTH_M, section, tapered_tip(section, direction))
            peak_x, peak = analytical.peak_bending_stress(beam, LOAD)
            solution = solve_cantilever(beam, MATERIAL, FORCE_N, N_ELEMENTS)
            root = analytical.bending_stress(beam, LOAD, 0)
            fem_root = bending_stress(beam, MATERIAL, solution, N_ELEMENTS, 0)
            fem_peak = bending_stress(beam, MATERIAL, solution, N_ELEMENTS, peak_x)
            rows.append(
                {
                    "Section": name,
                    "Taper": direction,
                    "Root stress (MPa)": root / 1e6,
                    "Root vs uniform": root / uniform_root - 1,
                    "FEM root vs uniform": fem_root / uniform_root - 1,
                    "Peak stress (MPa)": peak / 1e6,
                    "Peak x (mm)": peak_x * 1e3,
                    "FEM peak vs analytical": fem_peak / peak - 1,
                }
            )
    print(
        tabulate(
            rows,
            headers="keys",
            tablefmt="rounded_outline",
            floatfmt=("", "", "+.3f", ".1e", ".1e", "+.3f", ".1f", ".1e"),
        )
    )


if __name__ == "__main__":
    main()
