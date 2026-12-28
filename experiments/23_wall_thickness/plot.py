"""Validation accuracy and the response to a controlled thickness sweep."""

import pandas as pd

from beam_design.dataset import TARGET_COLUMNS
from experiments.plotting import COLORS, plt, save, setup

PAIRS = (
    ("A", "D", "Width and height"),
    ("B", "E", "Width, height and thickness"),
    ("C", "F", r"Section properties ($I$, $c$)"),
)
QUANTITIES = ("Tip deflection", "Peak stress")
UNITS = ("mm", "MPa")
LINEAR_COLOR = "#008fe0"


def plot_errors(results: pd.DataFrame) -> None:
    setup()
    fig, axes = plt.subplots(
        1, 2, figsize=(10.5, 3.9), sharey=True, layout="constrained"
    )
    fig.suptitle("Validation error by section inputs")
    n_seeds = results.Seed.nunique()
    labels = [label for _, _, label in PAIRS]
    for ax, title, unit in zip(axes, QUANTITIES, UNITS, strict=True):
        ax.set_title(title)
        metric = f"MAE ({unit})"
        for y, (linear, network, _) in enumerate(PAIRS):
            baseline = results.loc[results.Model == linear, metric].item()
            runs = results.loc[results.Model == network, metric]
            mean = runs.mean()
            ax.plot(
                baseline,
                y,
                "o",
                color=LINEAR_COLOR,
                ms=6.5,
                mfc="white",
                mew=1.7,
                label="Log-linear" if y == 0 else None,
            )
            ax.errorbar(
                mean,
                y,
                xerr=[[mean - runs.min()], [runs.max() - mean]],
                fmt="o",
                color=COLORS[2],
                ms=5,
                capsize=4.5,
                elinewidth=1.6,
                capthick=1.5,
                label=f"Neural network (mean and range across {n_seeds} seeds)"
                if y == 0
                else None,
            )
        ax.set(
            yticks=range(len(PAIRS)),
            yticklabels=labels,
            ylim=(len(PAIRS) - 0.5, -0.5),
            xlabel=f"Mean absolute error ({unit})",
        )
        ax.set_xlim(left=-0.04 * ax.get_xlim()[1])
        ax.tick_params(axis="y", length=0, pad=7)
        ax.locator_params(axis="x", nbins=7, steps=[1, 2, 5, 10])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, __file__, "validation_mae")


def plot_sweep(curves: pd.DataFrame) -> None:
    setup()
    fig, axes = plt.subplots(
        2, 3, figsize=(11, 6.5), layout="constrained", sharex=True, sharey="row"
    )
    fig.suptitle("Predicted responses as wall thickness increases")
    x = curves.index
    for col, (linear, network, label) in enumerate(PAIRS):
        axes[0, col].set_title(label)
        models = [
            m for m in curves.columns.unique(level=0) if m.startswith(f"{network}:")
        ]
        for row, target in enumerate(TARGET_COLUMNS):
            ax = axes[row, col]
            ax.plot(
                x,
                curves["Analytical"][target],
                color="#292929",
                lw=1.5,
                label="Analytical",
                zorder=3,
            )
            ax.plot(
                x,
                curves[linear][target],
                color=LINEAR_COLOR,
                linestyle="none",
                marker="o",
                ms=6.5,
                mfc="white",
                mew=1.7,
                markevery=10,
                label="Log-linear",
                zorder=4,
            )
            for i, model in enumerate(models):
                ax.plot(
                    x,
                    curves[model][target],
                    color=COLORS[2],
                    alpha=0.5,
                    lw=1.1,
                    label="Network runs" if i == 0 else None,
                )
            ax.plot(
                x,
                curves[network][target],
                color=COLORS[2],
                lw=2.3,
                label="Network mean",
            )
            ax.margins(y=0.09)
            ax.locator_params(axis="y", nbins=6)
            ax.set_ylim(bottom=0)
            if col == 0:
                ax.set_ylabel(f"{QUANTITIES[row]} ({UNITS[row]})")
        axes[1, col].set_xlabel("Wall thickness (mm)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4
    )
    save(fig, __file__, "thickness_sweep")
