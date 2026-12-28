"""Compare how each network responds to the same change in wall thickness."""

import pandas as pd

from beam_design.dataset import TARGET_COLUMNS
from experiments.plotting import COLORS, plt, save, setup

LABELS = {
    "A": "Raw inputs",
    "B": "Log inertia only",
    "C": "Log all inputs",
    "D": "Log inputs and targets",
}


def plot_sweep(actual: pd.DataFrame, predictions: pd.DataFrame) -> None:
    """Plot physical responses in mm and MPa against wall thickness in mm."""
    setup()
    fig, axes = plt.subplots(
        2, 4, figsize=(12, 6), sharex=True, sharey="row", layout="constrained"
    )
    fig.suptitle("Effect of wall thickness on one validation beam")
    x = actual.index
    for col, (model, label) in enumerate(LABELS.items()):
        axes[0, col].set_title(label, fontsize=12)
        for row, target in enumerate(TARGET_COLUMNS):
            ax = axes[row, col]
            runs = predictions[model].xs(target, axis=1, level=1)
            ax.plot(
                x,
                actual[target],
                color="#292929",
                zorder=3,
                linestyle=(0, (4, 3)),
                lw=1.5,
                label="Analytical",
            )
            for i, seed in enumerate(runs):
                ax.plot(
                    x,
                    runs[seed],
                    color=COLORS[2],
                    lw=1.15,
                    alpha=0.55,
                    label=f"Network runs ({len(runs.columns)} seeds)"
                    if i == 0
                    else None,
                )
            ax.plot(
                x,
                runs.mean(axis=1),
                color=COLORS[2],
                lw=2.4,
                label="Network mean",
            )
            ax.margins(y=0.08)
            ax.locator_params(axis="x", nbins=5)
            ax.locator_params(axis="y", nbins=6, steps=[1, 2, 3, 5, 10])
        axes[1, col].set_xlabel("Wall thickness (mm)")
    for ax in axes[:, 0]:
        ax.set_ylim(bottom=0)
    axes[0, 0].set_ylabel("Tip deflection (mm)")
    axes[1, 0].set_ylabel("Peak stress (MPa)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3
    )
    save(fig, __file__, "thickness_sweep")
