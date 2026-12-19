"""Which section shape gives the stiffest and strongest beam for the same area?"""

from math import pi, sqrt

from tabulate import tabulate

from beam_design.analytical import bending_stress, tip_deflection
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
AREA_M2 = 480e-6
HEIGHT_M = 0.040
THICKNESS_M = 0.004


def equal_area_sections() -> dict:
    """Return sections of area AREA_M2, solving each width from the area."""
    a, h, t = AREA_M2, HEIGHT_M, THICKNESS_M
    flange_width = (a - t * (h - 2 * t)) / (2 * t)
    return {
        "Rectangle": Rectangle(width=a / h, height=h),
        # A solid circle can't match both area and height.
        "Circle": Circle(diameter=sqrt(4 * a / pi)),
        "Hollow circle": HollowCircle(
            outer_diameter=h, inner_diameter=sqrt(h**2 - 4 * a / pi)
        ),
        "Hollow rectangle": HollowRectangle(
            width=(a - 2 * t * h + 4 * t**2) / (2 * t), height=h, wall_thickness=t
        ),
        "I-beam": IBeam(flange_width, h, t, t),
        "C-channel": CChannel(flange_width, h, t, t),
        "T-section": TSection((a - t * (h - t)) / t, h, t, t),
        "L-section": LSection(width=(a - t * h) / t + t, height=h, thickness=t),
        "U-channel": UChannel(width=(a - 2 * t * (h - t)) / t, height=h, thickness=t),
    }


def main() -> None:
    rows = []
    for name, section in equal_area_sections().items():
        beam = Beam(LENGTH_M, section)
        rows.append(
            {
                "Section": name,
                "I (cm⁴)": section.inertia * 1e8,
                "Tip (µm)": tip_deflection(beam, MATERIAL, LOAD) * 1e6,
                "Peak root stress (MPa)": bending_stress(beam, LOAD, x=0) / 1e6,
            }
        )
    rows.sort(key=lambda row: row["Tip (µm)"])
    rectangle = next(row for row in rows if row["Section"] == "Rectangle")
    for row in rows:
        row["Tip vs rectangle"] = row["Tip (µm)"] / rectangle["Tip (µm)"]
        row["|Stress| vs rectangle"] = abs(
            row["Peak root stress (MPa)"] / rectangle["Peak root stress (MPa)"]
        )

    print(
        tabulate(
            rows,
            headers="keys",
            tablefmt="rounded_outline",
            floatfmt=("", ".2f", ".2f", "+.3f", ".2f", ".2f"),
        )
    )


if __name__ == "__main__":
    main()
