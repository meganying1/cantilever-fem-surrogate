"""Do the taper-only models extrapolate beyond their training ratios?"""

from importlib import import_module

import numpy as np
import pandas as pd
import torch

previous = import_module("experiments.29_taper_curvature.experiment")
loads = previous.loads
TRAIN_MIN = 0.4
TRAIN_MAX = 0.8
REGIONS = ("below", "interior", "above")
TARGET = previous.TARGET


def designs() -> pd.DataFrame:
    """Hold out both lengths and ratios; keep test lengths identical across regions."""
    lengths = loads.base.designs()[["length_m", "split"]].drop_duplicates()
    train_ratios = np.linspace(TRAIN_MIN, TRAIN_MAX, 20)
    gaps = np.diff(train_ratios)
    # Validation and interpolation test use different positions in each training gap.
    ranges = (
        ("training", "training", train_ratios),
        ("validation", "validation", train_ratios[:-1] + 0.5 * gaps),
        ("familiar", "below", np.linspace(0.25, TRAIN_MIN, 9)[:-1]),
        ("familiar", "interior", train_ratios[:-1] + 0.25 * gaps),
        ("familiar", "above", np.linspace(TRAIN_MAX, 1.0, 9)[1:]),
    )
    frames = [
        lengths.loc[lengths.split == length_split, ["length_m"]]
        .merge(pd.DataFrame({"height_ratio": ratios}), how="cross")
        .assign(
            split=region,
            taper="unseen" if region in REGIONS else region,
        )
        for length_split, region, ratios in ranges
    ]
    return pd.concat(frames, ignore_index=True).merge(
        pd.DataFrame({"is_distributed": [0, 1]}), how="cross"
    )


def format_panel(ax) -> None:
    """Mark the training interval on every panel for direct comparison."""
    for boundary in (TRAIN_MIN, TRAIN_MAX):
        ax.axvline(boundary, color="0.4", ls="--", lw=1.1, zorder=1)
    ax.axhline(0, color="0.45", lw=1.0, zorder=1)
    ax.set_xlim(0.235, 1.015)


def plot_errors(errors: pd.DataFrame) -> None:
    """Show each comparison at full scale and isolate its smaller errors."""
    from experiments.plotting import COLORS, plt, save, setup

    setup()
    count = errors.index.get_level_values("height_ratio").nunique()
    fig, axes = plt.subplots(
        2, 2, figsize=(10.5, 6.6), sharey="row", layout="constrained"
    )
    fig.suptitle(f"Tip deflection error at {count} unseen taper ratios")
    for load, title in enumerate(("Tip load", "Uniformly distributed load")):
        overview, detail = axes[:, load]
        group = errors.xs(load, level="is_distributed")
        overview.set_title(title)
        format_panel(overview)
        interior = group.loc[TRAIN_MIN:TRAIN_MAX]
        detail.axhline(0, color="0.45", lw=1.0, zorder=1)
        for ax, values in ((overview, group), (detail, interior)):
            loads.plot_models(ax, values, markers=ax is detail)
            # Keep the regression visible where both errors approach zero.
            for line in ax.get_lines():
                if line.get_label() == "Interaction":
                    line.set_zorder(5)
                    line.set_label("Linear interaction")
        overview.set_xlim(0.235, 1.015)
        detail.set(
            xlim=(TRAIN_MIN, TRAIN_MAX),
            xticks=np.linspace(TRAIN_MIN, TRAIN_MAX, 5),
            xlabel="Tip-to-root height ratio, r",
        )
    axes[0, 0].set_ylabel("Interaction and NN\nSigned error vs. FEM (%)")
    axes[1, 0].set_ylabel("Within training range\nSigned error vs. FEM (%)")
    loads.model_legend(fig, axes[0, 0], axes[1, 0])
    save(fig, __file__, "network_errors")

    fig, axes = plt.subplots(
        2, 2, figsize=(10.5, 6.6), sharex=True, sharey="row", layout="constrained"
    )
    fig.suptitle(f"Tip deflection error at {count} unseen taper ratios")
    zoom = 8
    for load, title in enumerate(("Tip load", "Uniformly distributed load")):
        overview, detail = axes[:, load]
        group = errors.xs(load, level="is_distributed")
        x = group.index
        overview.set_title(title)
        for ax in (overview, detail):
            format_panel(ax)
        overview.plot(
            x,
            group["shared curvature"],
            color=COLORS[1],
            ls=":",
            lw=1.5,
            label="Shared curvature",
        )
        overview.plot(
            x,
            group["separate curvature"],
            color="#008fe0",
            ls="--",
            lw=1.5,
            label="Separate curvatures",
        )
        detail.plot(
            x,
            group["separate curvature"],
            "--o",
            color="#008fe0",
            mfc="white",
            mew=1.4,
            ms=6,
            lw=1.5,
            label="Separate curvatures",
        )
        detail.text(
            0.97,
            0.93,
            f"{zoom}× vertical zoom",
            transform=detail.transAxes,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
            ha="right",
            va="top",
            fontsize=10,
            color="0.23",
        )
        detail.set_xlabel("Tip-to-root height ratio, r")
    overview_limit = max(abs(y) for y in axes[0, 0].get_ylim())
    detail_limit = max(abs(y) for y in axes[1, 0].get_ylim())
    limit = max(overview_limit, zoom * detail_limit)
    axes[0, 0].set_ylim(-limit, limit)
    axes[1, 0].set_ylim(-limit / zoom, limit / zoom)
    axes[0, 0].set_ylabel("Both quadratic fits\nSigned error vs. FEM (%)")
    axes[1, 0].set_ylabel("Separate curvatures only\nSigned error vs. FEM (%)")
    loads.model_legend(fig, axes[0, 0], axes[1, 0])
    save(fig, __file__, "curvature_errors")


def main() -> None:
    torch.set_num_threads(1)
    grid = designs()
    loads.check_mesh(grid)
    scores, errors, weights = previous.evaluate(loads.dataset(grid))
    print(weights.to_string(na_rep="omitted"))
    print(scores.to_string(index=False))
    summary = scores.assign(model=scores.model.replace(r"^NN .*", "NN", regex=True))
    print(
        summary.groupby(["split", "distributed", "model"])[["MAE_mm", "MAPE_pct"]]
        .mean()
        .to_string()
    )
    print(errors.to_string())
    plot_errors(errors)


if __name__ == "__main__":
    main()
