"""Compare stress recovery within an element and across mesh sizes."""

from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np

from beam_design import analytical
from beam_design.fem import solve_cantilever, stress_profile
from experiments.plotting import COLORS, save, setup

_exp = import_module("experiments.11_distributed_load_fem_error.experiment")
BEAM = _exp.BEAM
DISTRIBUTED_LOAD = _exp.DISTRIBUTED_LOAD
MATERIAL = _exp.MATERIAL
MESHES = _exp.MESHES
N_ELEMENTS = _exp.N_ELEMENTS
POINTS = _exp.POINTS
TIP_LOAD = _exp.TIP_LOAD
error_scale = _exp.error_scale
stress_error = _exp.stress_error


def plot_element_stress_error() -> None:
    setup()
    xi = np.linspace(0, 1, 201)
    h = BEAM.length / N_ELEMENTS
    solution = solve_cantilever(BEAM, MATERIAL, DISTRIBUTED_LOAD, N_ELEMENTS)
    # The final element shows the curvature of the exact stress most clearly.
    x = BEAM.length - (1 - xi) * h
    exact = (
        np.array([analytical.bending_stress(BEAM, DISTRIBUTED_LOAD, s) for s in x])
        / 1000
    )
    fem = stress_profile(BEAM, MATERIAL, solution, N_ELEMENTS, x) / 1000
    fig, (top, ax) = plt.subplots(
        2, 1, sharex=True, figsize=(8.8, 6.6), layout="constrained"
    )
    top.plot(xi, exact, label="Analytical")
    top.plot(xi, fem, label="Cubic Hermite FEM")
    top.set(
        title=f"Top-fiber stress in element {N_ELEMENTS} ({x[0] * 1000:.0f}\N{EN DASH}{x[-1] * 1000:.0f} mm)",
        ylabel="Signed stress (kPa)",
    )

    theory = error_scale(N_ELEMENTS) / 1000 * (-6 * xi**2 + 6 * xi - 1)
    ax.plot(xi, theory, label="Predicted error")
    points = [*POINTS.values(), 1.0]
    for i in range(N_ELEMENTS):
        positions = np.minimum(BEAM.length, (i + np.array(points)) * h)
        stresses = stress_profile(BEAM, MATERIAL, solution, N_ELEMENTS, positions)
        values = [
            (stress - analytical.bending_stress(BEAM, DISTRIBUTED_LOAD, x)) / 1000
            for stress, x in zip(stresses, positions, strict=True)
        ]
        ax.scatter(
            points,
            values,
            facecolors="white",
            edgecolors=COLORS[1],
            linewidths=1.6,
            s=55,
            zorder=3,
            label="FEM samples" if i == 0 else None,
        )

    for panel, estimate, reference in [(top, fem, exact), (ax, theory, 0)]:
        panel.grid(False)
        panel.axhline(0, color="0.4", lw=0.8, zorder=1)
        for v in (POINTS["Gauss 1"], POINTS["Gauss 2"]):
            panel.axvline(v, color="0.5", ls=":", lw=1, zorder=1)
        for mask, color, label in [
            (estimate < reference, COLORS[3], "FEM too low"),
            (estimate > reference, COLORS[2], "FEM too high"),
        ]:
            panel.fill_between(
                xi,
                estimate,
                reference,
                where=mask,
                interpolate=True,
                color=color,
                alpha=0.24,
                lw=0,
                label=label if panel is top else None,
            )
    top.legend(loc="upper center", ncols=2, fontsize=10)
    ax.set(
        xticks=points,
        xticklabels=[
            f"{label}\n{v:.3g}"
            for label, v in zip(
                ["Start node", "Gauss 1", "Midpoint", "Gauss 2", "End node"],
                points,
                strict=True,
            )
        ],
        xlabel="Position within element (ξ)",
        ylabel="FEM $-$ analytical (kPa)",
        title="Identical stress error across all four elements",
    )
    ax.margins(x=0.03, y=0.10)
    ax.legend(loc="lower center", fontsize=10)
    # Center the heading on the plots, excluding the left margin for axis labels.
    top.annotate(
        "Bending stress under a uniformly distributed load",
        xy=(0.5, 1),
        xycoords="axes fraction",
        xytext=(0, 27),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=15,
    )
    save(fig, __file__, "element_stress_error")


def plot_mesh_convergence() -> None:
    """Show convergence and roundoff on separate vertical scales."""
    setup()
    fig, (dist, tip) = plt.subplots(1, 2, figsize=(10.2, 4.9), layout="constrained")
    fig.suptitle("Clamp stress error under mesh refinement", fontsize=15)

    for ax, load, title, color, marker in [
        (dist, DISTRIBUTED_LOAD, "Distributed load", COLORS[0], "o"),
        (tip, TIP_LOAD, "Tip load", COLORS[1], "s"),
    ]:
        ref = abs(analytical.bending_stress(BEAM, load, 0))
        errors = [abs(stress_error(load, n, 0)) / ref for n in MESHES]
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(MESHES, labels=[str(n) for n in MESHES])
        ax.set(
            title=title,
            xlabel="Number of elements, N",
            ylabel="Absolute relative error",
        )
        ax.grid(False, axis="x")
        ax.scatter(
            MESHES,
            errors,
            color=color,
            marker=marker,
            s=58,
            edgecolors="white",
            linewidths=0.8,
            label="FEM",
            zorder=3,
        )
        ax.margins(x=0.065, y=0.1)

    ref_dist = abs(analytical.bending_stress(BEAM, DISTRIBUTED_LOAD, 0))
    dist.plot(
        MESHES,
        [error_scale(n) / ref_dist for n in MESHES],
        color="#344b5e",
        lw=1.5,
        label=r"Theory $1/(6N^2)$",
    )
    dist.legend(loc="upper right", fontsize=10)
    save(fig, __file__, "mesh_convergence")


def main() -> None:
    plot_element_stress_error()
    plot_mesh_convergence()


if __name__ == "__main__":
    main()
