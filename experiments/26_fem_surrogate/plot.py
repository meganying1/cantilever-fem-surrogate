"""Compare held-out errors and local length scaling at fixed taper."""

import pandas as pd
from matplotlib.ticker import FuncFormatter

from beam_design.ml.preprocessing import positive_log
from experiments.plotting import COLORS, plt, save, setup


def exponents(data: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Compute log slopes along each taper, indexed by interval midpoint."""
    grid = predictions.set_index([data.height_ratio, data.length_m]).sort_index()
    lengths = grid.index.get_level_values("length_m").to_series(index=grid.index)
    step = positive_log(lengths.to_frame()).iloc[:, 0].groupby(level=0).diff()
    slopes = positive_log(grid).groupby(level=0).diff().div(step, axis=0)
    mid = (lengths + lengths.groupby(level=0).shift()) / 2
    return slopes.set_index(mid.rename("midpoint"), append=True).dropna()


def finish(fig, axes, limit, name, xlabel):
    for ax in axes:
        ax.axvline(
            limit, color="0.4", ls="--", lw=1.2, label=f"Training limit ({limit:.2f} m)"
        )
        ax.set_xlabel(xlabel)
    handles, labels = axes[0].get_legend_handles_labels()
    # Matplotlib places error bars after lines, even when drawn first.
    if name == "length_errors":
        handles[1], handles[2] = handles[2], handles[1]
        labels[1], labels[2] = labels[2], labels[1]
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=5,
        fontsize=10,
        columnspacing=1.1,
    )
    save(fig, __file__, name)


def plot_diagnostics(data, predictions, target):
    setup()
    limit = data.loc[data.split == "training", "length_m"].max()
    test = data[data.split.isin(["familiar", "longer"])]
    error = predictions.loc[test.index].sub(test[target], axis=0).abs()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), layout="constrained")
    fig.suptitle("Tip deflection error at held-out lengths")
    for ax, values, label in zip(
        axes,
        [error * 1000, error.div(test[target], axis=0) * 100],
        ["MAE (mm)", "MAPE (%)"],
        strict=True,
    ):
        means = values.groupby(test.length_m).mean()
        runs = means.drop(columns="log-linear")
        ax.scatter(
            means.index,
            means["log-linear"],
            s=36,
            zorder=4,
            facecolors="white",
            edgecolors="#008fe0",
            linewidths=1.4,
            label="Log-linear",
        )
        ax.errorbar(
            means.index,
            runs.mean(axis=1),
            yerr=runs.std(axis=1, ddof=1),
            fmt="o",
            color=COLORS[2],
            markersize=6,
            elinewidth=1.4,
            capsize=3,
            label=f"Neural network (mean ± 1 SD across {len(runs.columns)} seeds)",
            zorder=3,
        )
        ax.set(
            yscale="log",
            ylabel=label + ", log scale",
            xticks=[0.35, 0.45, 0.55, 0.65, 0.7, 0.75, 0.8],
        )
        ax.set_yticks(
            [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
            if ax is axes[0]
            else [0.2, 0.4, 0.8, 1.5, 3, 6, 12]
        )
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.minorticks_off()
    finish(fig, axes, limit, "length_errors", "Length (m)")

    slopes = exponents(data, predictions)
    grouped = slopes.groupby(level="midpoint")
    means = grouped.mean()
    fig, axes = plt.subplots(
        1, 3, figsize=(10.5, 4.1), sharey=True, layout="constrained"
    )
    fig.suptitle("Effective length exponent at fixed taper")
    for ax, model in zip(axes, means.drop(columns="log-linear"), strict=True):
        ax.set_title(f"NN seed {model.split()[-1]}", fontsize=11)
        ax.fill_between(
            means.index,
            grouped[model].quantile(0.1),
            grouped[model].quantile(0.9),
            color=COLORS[2],
            alpha=0.18,
            label="NN 10th to 90th percentile",
        )
        ax.axhline(3, color="0.25", ls=":", lw=1.5, label="Cubic scaling (p = 3)")
        ax.scatter(
            means.index,
            means[model],
            color=COLORS[2],
            marker="D",
            s=13,
            label="Mean across tapers",
        )
        ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    axes[0].set_ylabel("Length exponent")
    finish(fig, axes, limit, "length_exponent", "Interval midpoint (m)")
