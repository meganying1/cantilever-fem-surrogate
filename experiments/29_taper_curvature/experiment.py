"""Can quadratic taper features match the network on unseen tapers?"""

from importlib import import_module

import pandas as pd
import torch

from beam_design.ml import regression
from beam_design.ml.evaluation import validate_predictions

loads = import_module("experiments.28_taper_loads.experiment")
TARGET = loads.TARGET
FEATURES = loads.FEATURES


def fit_quadratic(
    train: pd.DataFrame, *, separate: bool
) -> regression.FittedRegression:
    """Use x = ln(r) and t = is_distributed. Only the separate model adds t*x²."""
    terms: list[regression.InteractionTerm] = [
        ("height_ratio", "is_distributed"),
        ("height_ratio", "height_ratio"),
    ]
    if separate:
        terms.append(("height_ratio", "height_ratio", "is_distributed"))
    return regression.fit(
        train,
        feature_columns=FEATURES,
        categorical_columns=["is_distributed"],
        target_columns=["g"],
        interaction_terms=terms,
    )


def evaluate(
    data: pd.DataFrame, epochs: int = 200
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Rerun Experiment 28 and retain its linear interaction and network runs."""
    scores, _, _, errors = loads.evaluate(data, epochs=epochs)
    scores = scores[scores.model != "shared"]
    errors = errors.drop(columns="shared")
    train = data[data.split == "training"]
    test = data[data.taper == "unseen"]
    inputs = test[FEATURES]
    rows = []
    weights = {}
    for model in ("shared curvature", "separate curvature"):
        fitted = fit_quadratic(train, separate=model == "separate curvature")
        weights[model] = fitted.weights["g"]
        g = regression.predict(inputs, fitted)["g"]
        prediction = (g * loads.previous.scale(test)).to_frame(TARGET)
        validate_predictions(test[[TARGET]], prediction)
        difference = prediction[TARGET] - test[TARGET]
        percent = 100 * difference / test[TARGET]
        errors[model] = percent.groupby([test.is_distributed, test.height_ratio]).mean()
        for (split, load), group in test.groupby(["split", "is_distributed"]):
            rows.append(
                {
                    "model": model,
                    "split": split,
                    "distributed": load,
                    "MAE_mm": 1000 * difference.loc[group.index].abs().mean(),
                    "MAPE_pct": percent.loc[group.index].abs().mean(),
                }
            )
    return (
        pd.concat([scores, pd.DataFrame(rows)], ignore_index=True),
        errors,
        pd.DataFrame(weights),
    )


def plot_errors(errors: pd.DataFrame) -> None:
    """Compare curvature assumptions, then magnify the remaining signed error."""
    from experiments.plotting import COLORS, plt, save, setup

    setup()
    fig, axes = plt.subplots(
        2, 2, figsize=(10.5, 6.6), sharex=True, sharey="row", layout="constrained"
    )
    fig.suptitle("Tip deflection error at 19 unseen taper ratios")
    zoom = 30
    for load, title in enumerate(("Tip load", "Uniformly distributed load")):
        overview, detail = axes[:, load]
        group = errors.xs(load, level="is_distributed")
        x = group.index
        overview.set_title(title)
        for ax in (overview, detail):
            ax.axhline(0, color="0.45", lw=1.0, zorder=1)
            ax.set_xlim(0.25, 1)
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
        runs = group[[f"NN {seed}" for seed in loads.SEEDS]]
        overview.errorbar(
            x,
            runs.mean(axis=1),
            yerr=runs.std(axis=1),
            fmt="D",
            ms=5,
            color=COLORS[3],
            elinewidth=1.4,
            capsize=3,
            zorder=3,
            label=f"NN (mean ± 1 SD across {len(loads.SEEDS)} seeds)",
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
            ha="right",
            va="top",
            fontsize=10,
            color="0.23",
        )
        detail.set_xlabel("Tip-to-root height ratio, r")
    # Keep the same vertical magnification even if a new seed widens the error bars.
    overview_limit = max(abs(y) for y in axes[0, 0].get_ylim())
    detail_limit = max(abs(y) for y in axes[1, 0].get_ylim())
    limit = max(overview_limit, zoom * detail_limit)
    axes[0, 0].set_ylim(-limit, limit)
    axes[1, 0].set_ylim(-limit / zoom, limit / zoom)
    axes[0, 0].set_ylabel("Quadratics and NN\nSigned error vs. FEM (%)")
    axes[1, 0].set_ylabel("Separate curvatures only\nSigned error vs. FEM (%)")
    loads.model_legend(fig, axes[0, 0], axes[1, 0])
    save(fig, __file__, "curvature_errors")


def main() -> None:
    torch.set_num_threads(1)
    grid = loads.designs()
    loads.check_mesh(grid)
    scores, errors, weights = evaluate(loads.dataset(grid))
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
