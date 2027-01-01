"""Compare width and height taper on seven near-clamp stress profiles."""

from importlib import import_module
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from beam_design import analytical
from beam_design.geometry import TaperedBeam
from experiments.plotting import COLORS, save, setup

_exp = import_module("experiments.08_single_direction_taper.experiment")
LENGTH_M = _exp.LENGTH_M
LOAD = _exp.LOAD
SECTIONS = _exp.SECTIONS
TIP_TO_ROOT_RATIO = _exp.TIP_TO_ROOT_RATIO
tapered_tip = _exp.tapered_tip

# Group sections by whether their height-taper peak moves away from the clamp.
PANEL_ORDER = (
    "Rectangle",
    "T-section",
    "L-section",
    "U-channel",
    "Hollow rectangle",
    "I-beam",
    "C-channel",
)


class TaperStyle(TypedDict, total=False):
    color: str
    marker: str
    markersize: float
    markerfacecolor: str
    markeredgewidth: float


def main() -> None:
    setup()
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.8), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.09, right=0.985, top=0.81, bottom=0.13, wspace=0.15, hspace=0.36
    )
    fig.suptitle(
        "How taper direction changes bending stress near the clamp",
        y=0.985,
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.5,
        0.904,
        f"Tip-to-root ratio = {TIP_TO_ROOT_RATIO:g}   •   {LENGTH_M * 1000:g} mm span   •   {LOAD.force_n:g} N tip load",
        ha="center",
    )
    fig.supxlabel("Distance from clamp (mm)", y=0.028, fontsize=12)
    fig.supylabel(
        "Bending stress magnitude relative to the clamp", x=0.005, fontsize=12
    )

    # Display the first half of the span, but search the entire beam for maxima.
    positions = np.linspace(0, LENGTH_M / 2, 140)
    end_mm = positions[-1] * 1000
    # An open square can surround the dot when both peaks occur at the clamp.
    styles: dict[str, TaperStyle] = {
        "width": {
            "color": COLORS[0],
            "marker": "s",
            "markersize": 9,
            "markerfacecolor": "white",
            "markeredgewidth": 1.7,
        },
        "height": {"color": COLORS[1], "marker": "o", "markersize": 5},
    }
    for ax, name in zip(axes.flat[:-1], PANEL_ORDER, strict=True):
        section = SECTIONS[name]
        ax.set_title(name, fontsize=12, pad=8)
        ax.axhline(1, color="0.45", ls=":", lw=1.3)
        for direction, style in styles.items():
            beam = TaperedBeam(LENGTH_M, section, tapered_tip(section, direction))
            root = analytical.bending_stress(beam, LOAD, 0)
            profile = [
                abs(analytical.bending_stress(beam, LOAD, x) / root) for x in positions
            ]
            ax.plot(positions * 1000, profile, color=style["color"], lw=2)
            peak_x, peak = analytical.peak_bending_stress(beam, LOAD)
            peak_mm, ratio = peak_x * 1000, abs(peak / root)
            ax.plot(peak_mm, ratio, ls="none", zorder=4, **style)
            if peak_mm > 0:
                ax.annotate(
                    f"{round(peak_mm, 1):g} mm\n({ratio - 1:+.2%})",
                    (peak_mm, ratio),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    linespacing=1.05,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
                    color="0.2",
                    fontsize=10,
                )
        ax.set(
            xlim=(-8, end_mm + 3),
            xticks=np.linspace(0, end_mm, 4),
            ylim=(0.48, 1.18),
            yticks=np.arange(5, 12) / 10,
        )
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.tick_params(labelbottom=True, labelsize=9)

    key = axes[-1, -1]
    key.axis("off")
    handles = [
        Line2D([], [], label=f"{direction.capitalize()} taper", lw=2, **style)
        for direction, style in styles.items()
    ]
    handles.append(Line2D([], [], color="0.45", ls=":", label="Stress at clamp"))
    key.legend(handles=handles, loc="upper left", handlelength=3, labelspacing=0.85)
    key.text(
        0.05,
        0.42,
        "Markers show peak stress.\nA dot inside a square means\nboth peaks occur at the clamp.",
        transform=key.transAxes,
        va="top",
        fontsize=10,
        linespacing=1.5,
    )
    save(fig, __file__, "stress_profiles")


if __name__ == "__main__":
    main()
