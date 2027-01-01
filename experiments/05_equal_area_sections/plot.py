"""Compare equal-area section geometry, deflection and stress."""

from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from matplotlib.lines import Line2D

from beam_design import analytical
from beam_design.geometry import Beam, Circle, HollowCircle
from experiments.plotting import COLORS, save, setup

_exp = import_module("experiments.05_equal_area_sections.experiment")
LENGTH_M = _exp.LENGTH_M
LOAD = _exp.LOAD
MATERIAL = _exp.MATERIAL
equal_area_sections = _exp.equal_area_sections

ROW_SHADE = "#e2ecf1"
BASELINE_COLOR = "#41464b"


def draw_section(ax, section, name: str, background: str) -> None:
    """Draw dimensions in mm using the same scale for all cross sections."""
    h = section.height * 1000

    def rect(x, y, w, height, color=COLORS[0]):
        ax.add_patch(patches.Rectangle((x, y), w, height, facecolor=color))

    if isinstance(section, (Circle, HollowCircle)):
        ax.add_patch(patches.Circle((0, -h / 2), h / 2, color=COLORS[0]))
        if isinstance(section, HollowCircle):
            ax.add_patch(
                patches.Circle(
                    (0, -h / 2), section.inner_diameter * 500, color=background
                )
            )
    else:
        w = (
            section.flange_width if hasattr(section, "flange_width") else section.width
        ) * 1000
        if name == "Rectangle":
            rect(-w / 2, -h, w, h)
        elif name == "Hollow rectangle":
            t = section.wall_thickness * 1000
            rect(-w / 2, -h, w, h)
            rect(-w / 2 + t, -h + t, w - 2 * t, h - 2 * t, background)
        elif name in ("I-beam", "C-channel", "T-section"):
            f, t = section.flange_thickness * 1000, section.web_thickness * 1000
            rect(-w / 2, -f, w, f)
            bottom = f if name != "T-section" else 0
            if bottom:
                rect(-w / 2, -h, w, bottom)
            web_x = -w / 2 if name == "C-channel" else -t / 2
            rect(web_x, -h + bottom, t, h - f - bottom)
        else:
            t = section.thickness * 1000
            rect(-w / 2, -h, w, t)
            rect(-w / 2, -h + t, t, h - t)
            if name == "U-channel":
                rect(w / 2 - t, -h + t, t, h - t)
    y = -section.top_fiber_distance * 1000
    ax.plot([-46, 46], [y, y], color=COLORS[1], ls="--", lw=1.3)
    ax.text(-49, -h / 2, name, ha="right", va="center", fontsize=9.5)
    ax.set(xlim=(-114, 46), ylim=(-h / 2 - 24, -h / 2 + 24), aspect="equal", anchor="E")
    ax.axis("off")


def main() -> None:
    setup()
    sections = equal_area_sections()
    rows = []
    for name, section in sections.items():
        beam = Beam(LENGTH_M, section)
        rows.append(
            (
                name,
                analytical.tip_deflection(beam, MATERIAL, LOAD),
                abs(analytical.bending_stress(beam, LOAD, 0)),
            )
        )
    rows.sort(key=lambda row: row[1])
    baseline = next(row for row in rows if row[0] == "Rectangle")
    # Compare unrounded ratios so the shading follows the mechanics.
    ratios = np.array([row[1:] for row in rows]) / baseline[1:]
    different = ~np.isclose(ratios[:, 0], ratios[:, 1], rtol=1e-10, atol=0)
    fig = plt.figure(figsize=(11.6, 7.8))
    grid = fig.add_gridspec(
        len(rows),
        3,
        width_ratios=[2.15, 3, 3],
        hspace=0,
        wspace=0.065,
        left=0.015,
        right=0.985,
        top=0.825,
        bottom=0.09,
    )
    # Span the sketches and both bar panels with one band per selected row.
    for i, (name, _, _) in enumerate(rows):
        if different[i]:
            bounds = grid[i, :].get_position(fig)
            fig.add_artist(
                patches.Rectangle(
                    (bounds.x0, bounds.y0 + 0.05 * bounds.height),
                    bounds.width,
                    0.9 * bounds.height,
                    transform=fig.transFigure,
                    facecolor=ROW_SHADE,
                    edgecolor="none",
                    zorder=-1,
                )
            )
        ax = fig.add_subplot(grid[i, 0])
        draw_section(ax, sections[name], name, ROW_SHADE if different[i] else "white")

    for col, (title, color) in enumerate(
        [
            ("Tip deflection", COLORS[0]),
            ("Peak bending stress magnitude", COLORS[1]),
        ]
    ):
        ax = fig.add_subplot(grid[:, col + 1], facecolor="none")
        values = ratios[:, col]
        ax.barh(np.arange(len(rows)), values, color=color, height=0.53)
        ax.axvline(1, color=BASELINE_COLOR, ls="--", lw=1.3)
        ax.set(
            xlabel="Ratio to solid rectangle",
            yticks=[],
            ylim=(len(rows) - 0.5, -0.5),
            xlim=(0, ratios.max() + 0.64),
        )
        ax.set_title(title, fontsize=12, pad=9)
        for i, v in enumerate(values):
            # Keep labels clear of the 1× reference line.
            inside = v < 1
            ax.text(
                v - 0.04 if inside else v + 0.055,
                i,
                f"{v:.2f}×",
                va="center",
                ha="right" if inside else "left",
                color="white" if inside else "black",
                fontsize=9.5,
            )

    fig.suptitle(
        "Bending of equal-area cantilevers", fontsize=16, weight="bold", y=0.99
    )
    fig.text(
        0.5,
        0.932,
        "480 mm² per section   •   300 mm span   •   10 N tip load",
        ha="center",
    )
    fig.legend(
        handles=[
            Line2D([], [], color=COLORS[1], ls="--", lw=1.3, label="Neutral axis"),
            Line2D(
                [],
                [],
                color=BASELINE_COLOR,
                ls="--",
                lw=1.3,
                label="Solid rectangle (1×)",
            ),
            patches.Patch(
                facecolor=ROW_SHADE,
                label="Shaded rows have different deflection and stress ratios",
            ),
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.893),
        ncol=3,
        fontsize=10,
    )
    save(fig, __file__, "cross_section_comparison")


if __name__ == "__main__":
    main()
