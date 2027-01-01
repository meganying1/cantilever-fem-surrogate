"""Compare geometric coverage and raw fits on the same nonrectangle validation rows."""

from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from beam_design.dataset import RANGES, features_and_targets
from beam_design.ml.regression import fit, predict
from beam_design.ml.sections import coverage, load_splits
from experiments.plotting import COLORS, save, setup

training_sets = import_module(
    "experiments.15_section_generalization.experiment"
).training_sets

LABELS = {
    "Circle": "Circle",
    "HollowCircle": "Hollow circle",
    "HollowRectangle": "Hollow rectangle",
    "IBeam": "I-beam",
    "CChannel": "C-channel",
    "TSection": "T-section",
    "LSection": "L-section",
    "UChannel": "U-channel",
}
REGIONS = {
    "inside hull": "Inside hull",
    "ranges only": "In ranges, outside hull",
    "outside ranges": "Outside ranges",
}
TARGETS = ["Tip deflection (mm)", "Peak stress (MPa)"]


def rectangle_match(beams: pd.DataFrame) -> pd.Series:
    """Test dimension feasibility independently of the sampled five-input hull."""
    c = beams.extreme_fiber_m.abs()
    width = 1.5 * beams.inertia_m4 / c**3
    return (2 * c).between(*RANGES["height_m"]) & width.between(*RANGES["width_m"])


def plot_features(beams: pd.DataFrame) -> pd.Index:
    inside = rectangle_match(beams)
    pct = 100 * (~inside).groupby(beams.section).mean().sort_values(ascending=False)
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    h = np.geomspace(*RANGES["height_m"], 120)
    low, high = RANGES["width_m"]
    factor = h**3 / 12 * 1e12
    ax.fill_between(h * 500, low * factor, high * factor, color=COLORS[0], alpha=0.13)
    for width in (low, high):
        ax.plot(h * 500, width * factor, color=COLORS[0], lw=1)
    for mask, color, label in [
        (inside, COLORS[0], "Inside"),
        (~inside, COLORS[1], "Outside"),
    ]:
        points = beams.loc[mask]
        ax.scatter(
            points.extreme_fiber_m.abs() * 1e3,
            points.inertia_m4 * 1e12,
            s=10,
            alpha=0.5,
            color=color,
            linewidths=0,
            label=label,
        )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Extreme fiber distance |c| (mm)",
        ylabel="Second moment of area I (mm⁴)",
        title="Geometric coverage of the rectangle training domain",
    )
    for width, x, offset in [(high, 9, (-48, 45)), (low, 22, (36, -55))]:
        ax.annotate(
            f"b = {width * 1000:g} mm",
            (x, width * 1000 * (2 * x) ** 3 / 12),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            va="center",
            arrowprops={"arrowstyle": "->", "color": COLORS[0]},
            color=COLORS[0],
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
    ax.set_xticks([3, 5, 10, 20, 50], labels=["3", "5", "10", "20", "50"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.legend(loc="upper left", markerscale=2)
    rects = bars.barh([LABELS[n] for n in pct.index], pct, height=0.57, color=COLORS[1])
    bars.invert_yaxis()
    bars.grid(False, axis="y")
    bars.set(
        xlim=(0, 110),
        xticks=range(0, 101, 20),
        xlabel="Share of validation beams (%)",
        title="Outside the rectangle band",
    )
    bars.bar_label(rects, fmt="%.1f%%", padding=4, fontsize=10)
    save(fig, __file__, "features")

    return pct.index


MARKERS = [
    {"marker": "o", "s": 32, "color": COLORS[0], "zorder": 5},
    {"marker": "D", "s": 52, "color": COLORS[1], "zorder": 3},
    {"marker": "^", "s": 48, "color": COLORS[2], "zorder": 4},
]


def plot_strategies(
    errors: dict[str, pd.DataFrame], sections: pd.Series, order: pd.Index
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=True, layout="constrained")
    rows = np.arange(len(order))
    baseline, *mixed = errors.items()
    reference = baseline[1].groupby(sections).mean().loc[order]
    for j, (name, err) in enumerate(mixed, 1):
        delta = err.groupby(sections).mean().loc[order] - reference
        for i, ax in enumerate(axes):
            ax.scatter(delta.iloc[:, i], rows, label=name, **MARKERS[j])
    axes[0].set_yticks(rows, [LABELS[n] for n in order])
    axes[0].invert_yaxis()
    for ax, target in zip(axes, TARGETS, strict=True):
        ax.axvline(0, color="0.25", ls=":", lw=1.6)
        limit = max(abs(v) for v in ax.get_xlim())
        ax.set_xlim(-limit, limit)
        ax.set_xlabel("Δ MAE · " + target)
    fig.suptitle("Raw regression · change in MAE from training on 700 rectangles")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, __file__, "training_strategies")


def plot_coverage(errors: dict[str, pd.DataFrame], groups: pd.Series) -> None:
    fig, axes = plt.subplots(
        1, 2, figsize=(11.5, 4.5), sharey=True, layout="constrained"
    )
    rows = np.arange(len(REGIONS))
    for j, (name, err) in enumerate(errors.items()):
        mae = err.groupby(groups).mean().loc[list(REGIONS)]
        for i, ax in enumerate(axes):
            ax.scatter(mae.iloc[:, i], rows, label=name, **MARKERS[j])
    labels = [f"{name} (n={sum(groups == key)})" for key, name in REGIONS.items()]
    axes[0].set_yticks(rows, labels)
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    for ax, title, unit in zip(
        axes, ["Tip deflection", "Peak stress"], ["mm", "MPa"], strict=True
    ):
        ax.set_title(title)
        ax.set_xlabel(f"MAE ({unit})")
        ax.set_xlim(left=0)
    fig.suptitle("Raw regression error across rectangle-defined coverage regions")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        fontsize=10,
    )
    save(fig, __file__, "coverage_errors")


def main() -> None:
    setup()
    training, validation = load_splits()
    cohorts = training_sets(training)
    beams = validation[validation.section != "Rectangle"]
    x, actual = features_and_targets(beams)
    errors = {}
    for name, train in cohorts.items():
        label = "Rectangles" if name == "rectangles" else "Mixed"
        errors[f"{label} ({len(train):,})"] = (
            predict(x, fit(train, log_linear=False)) - actual
        ).abs() * [1e3, 1e-6]
    order = plot_features(beams)
    plot_strategies(errors, beams.section, order)
    groups = coverage(cohorts["rectangles"], beams, log=False)
    plot_coverage(errors, groups)


if __name__ == "__main__":
    main()
