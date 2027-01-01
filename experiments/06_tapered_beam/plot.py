"""Plot equal-volume taper profiles and FEM convergence."""

from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np

from beam_design import analytical
from experiments.plotting import COLORS, save, setup

_exp = import_module("experiments.06_tapered_beam.experiment")
CONVERGENCE_ELEMENTS = _exp.CONVERGENCE_ELEMENTS
LENGTH_M = _exp.LENGTH_M
LOAD = _exp.LOAD
MATERIAL = _exp.MATERIAL
MEAN_HEIGHT_M = _exp.MEAN_HEIGHT_M
TIP_TO_ROOT_RATIOS = _exp.TIP_TO_ROOT_RATIOS
fem_tip_and_stress = _exp.fem_tip_and_stress
make_beam = _exp.make_beam


def plot_profiles() -> None:
    """Compare displacement and outer-fiber stress along equal-volume beams."""
    setup()
    x = np.linspace(0, LENGTH_M, 301)
    x_mm = x * 1000
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 7.4), sharex=True)
    fig.subplots_adjust(top=0.82, bottom=0.09, left=0.09, right=0.91, hspace=0.09)
    deflection_ax, stress_ax = axes
    for ax in axes:
        ax.axvline(x_mm[-1] / 2, color="0.45", ls="--", lw=1.1, zorder=1)
        ax.set_xlim(-4, x_mm[-1] + 2)
    for ratio, color in zip(TIP_TO_ROOT_RATIOS, COLORS, strict=True):
        beam = make_beam(ratio)
        deflection_um = [
            analytical.deflection(beam, MATERIAL, LOAD, s) * 1e6 for s in x
        ]
        deflection_ax.plot(x_mm, deflection_um, color=color, label=f"r = {ratio:g}")
        deflection_ax.annotate(
            f"{deflection_um[-1]:.2f} µm",
            (x_mm[-1], deflection_um[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=color,
            fontsize=10,
        )
        stress_ax.plot(
            x_mm,
            [abs(analytical.bending_stress(beam, LOAD, s)) / 1e6 for s in x],
            color=color,
        )
        peak_x, peak = analytical.peak_bending_stress(beam, LOAD)
        peak_mm, peak_mpa = peak_x * 1000, abs(peak) / 1e6
        stress_ax.scatter(peak_mm, peak_mpa, color=color, zorder=3)
        # At r = 0.5 the flat root can put the numerical maximum just above zero.
        # Only annotate peaks away from the clamp at the displayed precision.
        if round(peak_mm) > 0:
            stress_ax.annotate(
                f"Peak at {peak_mm:.0f} mm for r = {ratio:g}",
                (peak_mm, peak_mpa),
                xytext=(0, 48),
                textcoords="offset points",
                ha="center",
                fontsize=10,
                arrowprops={"arrowstyle": "->", "color": "0.3", "shrinkB": 5},
            )
    stress_ax.plot([], [], "o", color="0.3", label="Peak stress")
    fig.legend(ncol=5, loc="center", bbox_to_anchor=(0.5, 0.86), columnspacing=1.5)
    deflection_ax.set_ylabel("Downward deflection (µm)")
    deflection_ax.invert_yaxis()
    stress_ax.set(
        ylabel="Bending stress magnitude (MPa)",
        xlabel="Distance from clamp (mm)",
    )
    fig.suptitle(
        "Effect of taper ratio on cantilever deflection and bending stress",
        fontsize=15,
        weight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.921,
        f"Equal volume   •   Mean height = {MEAN_HEIGHT_M * 1000:g} mm   •   r = tip height / root height",
        ha="center",
    )
    save(fig, __file__, "beam_profiles")


def plot_convergence() -> None:
    """Compare the two FEM errors at the steepest taper as the mesh is refined."""
    setup()
    ratio = TIP_TO_ROOT_RATIOS[-1]
    beam = make_beam(ratio)
    peak_x, peak = analytical.peak_bending_stress(beam, LOAD)
    tip = analytical.tip_deflection(beam, MATERIAL, LOAD)
    pairs = np.array(
        [fem_tip_and_stress(beam, n, peak_x) for n in CONVERGENCE_ELEMENTS]
    )
    error_pct = 100 * np.abs(pairs / [tip, peak] - 1)

    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    fig.subplots_adjust(left=0.14, right=0.975, top=0.84, bottom=0.13)
    fig.suptitle(
        "Mesh convergence for a tapered cantilever", fontsize=15, weight="bold", y=0.98
    )
    fig.text(
        0.5,
        0.9,
        f"Tip-to-root height ratio r = {ratio:g}   •   {LENGTH_M * 1000:g} mm span   •   {LOAD.force_n:g} N tip load",
        ha="center",
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.plot(CONVERGENCE_ELEMENTS, error_pct[:, 0], "o-", label="Tip deflection")
    ax.plot(
        CONVERGENCE_ELEMENTS,
        error_pct[:, 1],
        "s-",
        label=f"Bending stress at x = {peak_x * 1000:.0f} mm",
    )
    # Offset the guide vertically so its slope is visible beside the tip errors.
    n = np.array(CONVERGENCE_ELEMENTS[-4:])
    guide = 6 * error_pct[-1, 0] * (n[-1] / n) ** 4
    ax.plot(n, guide, "--", color="0.35", lw=1.5)
    ax.annotate(
        "Fourth-order reference " + r"$(N^{-4})$" + "\nDoubling N divides error by 16",
        xy=(n[1], guide[1]),
        xytext=(42, 70),
        textcoords="offset points",
        ha="center",
        color="0.25",
        fontsize=10,
        arrowprops={"arrowstyle": "-", "color": "0.45", "shrinkB": 4},
    )
    ax.set_xticks(CONVERGENCE_ELEMENTS, labels=[str(n) for n in CONVERGENCE_ELEMENTS])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.6f}".rstrip("0").rstrip(".") + "%")
    ax.set(xlabel="Number of elements, N", ylabel="Absolute relative error")
    ax.legend(loc="lower left")
    save(fig, __file__, "fem_convergence")


def main() -> None:
    plot_profiles()
    plot_convergence()


if __name__ == "__main__":
    main()
