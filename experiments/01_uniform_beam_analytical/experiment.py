"""Can a 20% taller section offset a 20% longer cantilever?"""

from tabulate import tabulate

from beam_design.analytical import bending_stress, tip_deflection
from beam_design.geometry import Beam, Rectangle
from beam_design.loads import TipLoad
from beam_design.material import Material

MATERIAL = Material(youngs_modulus=70e9)
FORCE_N = 10
LOAD = TipLoad(FORCE_N)
WIDTH_M = 0.100

ORIGINAL = Beam(0.300, Rectangle(WIDTH_M, 0.010))
DESIGNS = {
    "Original": ORIGINAL,
    "A": Beam(0.360, Rectangle(WIDTH_M, 0.010)),
    "B": Beam(0.360, Rectangle(WIDTH_M, 0.012)),
}


def main() -> None:
    rows = []
    for name, beam in DESIGNS.items():
        section = beam.cross_section
        tip = tip_deflection(beam, MATERIAL, LOAD)
        stress = bending_stress(beam, LOAD, x=0)
        volume = beam.length * WIDTH_M * section.height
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


if __name__ == "__main__":
    main()
