"""Test the analytical taper threshold against sampled FEM peak locations."""

from collections import defaultdict
from importlib import import_module
from math import cos, pi, sin

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import offset_copy

from beam_design.geometry import Rectangle, TaperedBeam
from experiments.plotting import COLORS, save, setup

_exp = import_module("experiments.09_taper_peak_threshold.experiment")
LENGTH_M = _exp.LENGTH_M
OFFSETS = _exp.OFFSETS
PARTS = _exp.PARTS
ROOT = _exp.ROOT
fem_peak = _exp.fem_peak

CONFIGURATIONS = {
    1.0: (r"Fixed width ($r_b=1$)", COLORS[0]),
    0.8: (r"$r_b=0.8$", COLORS[1]),
    0.5: (r"$r_b=0.5$", COLORS[2]),
    0.2: (r"$r_b=0.2$", COLORS[3]),
    "Equal ratios": (r"Equal taper ($r_b=r_h$)", "#da9e18"),
}

DOT_SIZE = 6.5


def peak_locations() -> dict[tuple[float, float], list[str]]:
    """Group only exact matches in tested taper parameter and sampled location."""
    groups = defaultdict(list)
    for part, cases in PARTS.items():
        for offset, b, h in cases:
            tip = Rectangle(b * ROOT.width, h * ROOT.height)
            x, _ = fem_peak(TaperedBeam(LENGTH_M, ROOT, tip))
            key = part if part == "Equal ratios" else b
            groups[2 + offset, x * 1000].append(CONFIGURATIONS[key][1])
    return groups


def plot_location(ax, point, colors):
    """Center a compact ring of tied markers on their shared data coordinate."""
    n = len(colors)
    # Let neighboring markers overlap by a quarter of their diameter.
    radius = 0.75 * DOT_SIZE / (2 * sin(pi / n)) if n > 1 else 0
    for i, color in enumerate(colors):
        angle = 2 * pi * i / n - pi / 2
        transform = offset_copy(
            ax.transData,
            fig=ax.figure,
            x=radius * cos(angle),
            y=radius * sin(angle),
            units="points",
        )
        ax.plot(
            *point,
            "o",
            color=color,
            ms=DOT_SIZE,
            mec="white",
            mew=0.55,
            transform=transform,
            zorder=3,
        )
    if n > 1:
        ax.plot(*point, "o", color="#203447", ms=1.9, mec="white", mew=0.35, zorder=4)


def main() -> None:
    setup()
    groups = peak_locations()
    fig, ax = plt.subplots(figsize=(9, 6.4), layout="constrained")
    ax.grid(False, axis="x")
    ax.axhline(0, color="#8599a7", lw=1)
    ax.axvline(2, color="#526474", ls="--", lw=1.5)
    ax.set(
        xlim=(1.884, 2.116),
        ylim=(-5, 78),
        yticks=range(0, 71, 10),
        xlabel=r"Taper parameter, $r_b + 2r_h$",
        ylabel="FEM peak stress location (mm from clamp)",
    )
    ticks = sorted(2 + offset for offset in OFFSETS)
    ax.set_xticks(ticks, labels=[f"{t:.2f}" for t in ticks])
    ax.set_title("Peak stress location across the taper threshold", fontsize=16, pad=14)
    for x, label in [
        (1.942, "Predicted peak inside the span"),
        (2.058, "Predicted peak at the clamp"),
    ]:
        ax.text(x, 74, label, ha="center", va="center", color="#344b5e", weight="bold")

    for point, colors in groups.items():
        plot_location(ax, point, colors)

    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            color=color,
            markersize=DOT_SIZE,
            label=label,
        )
        for label, color in CONFIGURATIONS.values()
    ]
    ax.legend(
        handles=handles,
        title="Taper configuration",
        alignment="left",
        loc="center",
        bbox_to_anchor=(0.75, 0.57),
        handlelength=1,
        labelspacing=0.8,
        frameon=True,
        facecolor="white",
        framealpha=1,
        edgecolor="none",
        borderpad=1,
    )
    save(fig, __file__, "peak_location_vs_taper")


if __name__ == "__main__":
    main()
