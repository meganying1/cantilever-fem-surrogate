"""How does tapering a cantilever change its deflection and peak stress?"""

from tabulate import tabulate

from beam_design import analytical
from beam_design.fem import bending_stress, make_basis, make_mesh, solve_cantilever
from beam_design.geometry import Beam, Rectangle, TaperedBeam
from beam_design.loads import TipLoad
from beam_design.material import Material

MATERIAL = Material(youngs_modulus=70e9)
FORCE_N = 10.0
LOAD = TipLoad(FORCE_N)
LENGTH_M = 0.300
WIDTH_M = 0.020
MEAN_HEIGHT_M = 0.025
TIP_TO_ROOT_RATIOS = (1.0, 0.75, 0.5, 0.25)
N_ELEMENTS = 16
CONVERGENCE_ELEMENTS = (1, 2, 4, 8, 16, 32, 64)


def make_beam(ratio: float) -> Beam | TaperedBeam:
    """Return a beam whose height tapers linearly to ratio × the root height.

    Width is constant and the mean height is fixed, so every beam has the same
    volume.
    """
    root_height = 2 * MEAN_HEIGHT_M / (1 + ratio)
    root = Rectangle(WIDTH_M, root_height)
    if ratio == 1:
        return Beam(LENGTH_M, root)
    return TaperedBeam(LENGTH_M, root, Rectangle(WIDTH_M, ratio * root_height))


def predicted_peak_x(ratio: float) -> float:
    """Return where stress ~ (1 - t) / (1 - b t)^2 peaks, with b = 1 - ratio."""
    b = 1 - ratio
    return LENGTH_M * max(0.0, (2 * b - 1) / b) if b else 0.0


def fem_tip_and_stress(
    beam: Beam | TaperedBeam, n_elements: int, x: float
) -> tuple[float, float]:
    """Return FEM tip deflection (m) and stress at x (Pa)."""
    solution = solve_cantilever(beam, MATERIAL, FORCE_N, n_elements)
    tip = solution[make_basis(make_mesh(beam, n_elements)).nodal_dofs[0, -1]]
    return tip, bending_stress(beam, MATERIAL, solution, n_elements, x)


def main() -> None:
    rows = []
    for ratio in TIP_TO_ROOT_RATIOS:
        beam = make_beam(ratio)
        peak_x, peak_stress = analytical.peak_bending_stress(beam, LOAD)
        fem_tip, _ = fem_tip_and_stress(beam, N_ELEMENTS, peak_x)
        rows.append(
            {
                "Tip/root height": ratio,
                "Root h (mm)": beam.section_at(0).height * 1e3,
                "Tip h (mm)": beam.section_at(LENGTH_M).height * 1e3,
                "Tip (µm)": analytical.tip_deflection(beam, MATERIAL, LOAD) * 1e6,
                "FEM tip (µm)": fem_tip * 1e6,
                "Wall stress (MPa)": analytical.bending_stress(beam, LOAD, 0) / 1e6,
                "Peak stress (MPa)": peak_stress / 1e6,
                "Peak x (mm)": peak_x * 1e3,
                "Predicted peak x (mm)": predicted_peak_x(ratio) * 1e3,
            }
        )
    print(
        tabulate(
            rows,
            headers="keys",
            tablefmt="rounded_outline",
            floatfmt=("", ".1f", ".1f", ".2f", ".2f", ".3f", ".3f", ".1f", ".1f"),
        )
    )

    beam = make_beam(TIP_TO_ROOT_RATIOS[-1])
    peak_x, peak_stress = analytical.peak_bending_stress(beam, LOAD)
    exact_tip = analytical.tip_deflection(beam, MATERIAL, LOAD)
    convergence = []
    for n in CONVERGENCE_ELEMENTS:
        tip, stress = fem_tip_and_stress(beam, n, peak_x)
        convergence.append((n, abs(tip / exact_tip - 1), abs(stress / peak_stress - 1)))
    print(f"\nFEM convergence for tip/root height {TIP_TO_ROOT_RATIOS[-1]}:")
    print(
        tabulate(
            convergence,
            headers=("Elements", "Tip relative error", "Peak stress relative error"),
            tablefmt="rounded_outline",
            floatfmt=("", ".1e", ".1e"),
        )
    )


if __name__ == "__main__":
    main()
