"""Does a load-by-taper interaction improve predictions at unseen taper ratios?"""

from importlib import import_module
from itertools import pairwise

import numpy as np
import pandas as pd
import torch

from beam_design import analytical, fem
from beam_design.loads import DistributedLoad
from beam_design.ml import neural_network as nn
from beam_design.ml import regression
from beam_design.ml.evaluation import validate_predictions
from beam_design.ml.preprocessing import positive_log

previous = import_module("experiments.27_taper_generalization.experiment")
base = previous.base
TARGET = base.TARGET
FEATURES = ["height_ratio", "is_distributed"]
SEEDS = (0, 1, 2)


def designs() -> pd.DataFrame:
    """Pair both loads within each split. Test only at the 19 held-out midpoints."""
    grid = previous.designs()
    keep = grid.split.isin(["training", "validation"]) | (grid.taper == "unseen")
    return grid.loc[keep].merge(pd.DataFrame({"is_distributed": [0, 1]}), how="cross")


def fem_tip(length: float, ratio: float, distributed: int, elements: int) -> float:
    beam = base.make_beam(length, ratio)
    if not distributed:
        return base.fem_tip(beam, elements)
    load = DistributedLoad(base.LOAD.force_n / length)
    solution = fem.solve_cantilever(beam, base.MATERIAL, load, elements)
    basis = fem.make_basis(fem.make_mesh(beam, elements))
    return float(solution[basis.nodal_dofs[0, -1]])


def check_mesh(grid: pd.DataFrame) -> None:
    """Compare both meshes with independent moment integration at the longest length."""
    length = grid.length_m.max()
    for indicator, load in enumerate(
        (base.LOAD, DistributedLoad(base.LOAD.force_n / length))
    ):
        for elements in (base.ELEMENTS, 2 * base.ELEMENTS):
            errors = []
            for ratio in grid.height_ratio.unique():
                ref = analytical.tip_deflection(
                    base.make_beam(length, ratio), base.MATERIAL, load
                )
                errors.append(
                    abs(fem_tip(length, ratio, indicator, elements) / ref - 1)
                )
            worst = np.max(errors)
            if not worst < 1e-5:
                raise ValueError(f"Mesh check failed for {load}, {elements=}, {worst=}")
            print(
                f"{type(load).__name__}, {elements} elements, max relative error {worst:.3g}"
            )


def dataset(grid: pd.DataFrame) -> pd.DataFrame:
    columns = ["length_m", *FEATURES]
    values = [
        fem_tip(length, r, t, base.ELEMENTS)
        for length, r, t in grid[columns].itertuples(index=False, name=None)
    ]
    data = grid.assign(**{TARGET: values})
    return data.assign(g=data[TARGET] / previous.scale(data))


def network_inputs(data: pd.DataFrame) -> pd.DataFrame:
    """Keep the binary indicator out of the logarithm."""
    return positive_log(data[["height_ratio", "g"]]).assign(
        is_distributed=data.is_distributed
    )


def evaluate(
    data: pd.DataFrame, epochs: int = 200
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = data[data.split == "training"]
    valid = data[data.split == "validation"]
    test = data[data.taper == "unseen"]
    scores = []
    coefficients = {}
    errors = {}

    def score(model: str, g: pd.Series) -> None:
        prediction = (g * previous.scale(test)).to_frame(TARGET)
        validate_predictions(test[[TARGET]], prediction)
        difference = prediction[TARGET] - test[TARGET]
        errors[model] = (
            (100 * difference / test[TARGET])
            .groupby([test.is_distributed, test.height_ratio])
            .mean()
        )
        error = difference.abs()
        for (split, load), group in test.groupby(["split", "is_distributed"]):
            absolute = error.loc[group.index]
            scores.append(
                (
                    model,
                    split,
                    load,
                    1000 * absolute.mean(),
                    100 * (absolute / group[TARGET]).mean(),
                )
            )

    def load_ratio(g: pd.Series) -> pd.Series:
        # Compare equal-length pairs before averaging across lengths.
        paired = test.assign(g=g).pivot(
            index=["height_ratio", "length_m"], columns="is_distributed", values="g"
        )
        return (paired[1] / paired[0]).groupby(level="height_ratio").mean()

    ratios = {"FEM": load_ratio(test.g)}
    for model, terms in (
        ("shared", ()),
        ("interaction", (("height_ratio", "is_distributed"),)),
    ):
        fit = regression.fit(
            train,
            feature_columns=FEATURES,
            categorical_columns=["is_distributed"],
            target_columns=["g"],
            interaction_terms=terms,
        )
        coefficients[model] = fit.weights["g"]
        g = regression.predict(test[FEATURES], fit)["g"]
        ratios[model] = load_ratio(g)
        score(model, g)

    inputs = positive_log(test[["height_ratio"]]).assign(
        is_distributed=test.is_distributed
    )
    for seed in SEEDS:
        torch.manual_seed(seed)
        fitted = nn.fit(
            nn.NeuralNetwork(2, 1, (32, 32, 32)),
            network_inputs(train),
            network_inputs(valid),
            epochs=epochs,
            batch_size=128,
            learning_rate=0.001,
            feature_columns=FEATURES,
            target_columns=["g"],
        )
        g = np.exp(nn.predict(inputs, fitted)["g"])
        ratios[f"NN {seed}"] = load_ratio(g)
        score(f"NN {seed}", g)

    return (
        pd.DataFrame(
            scores, columns=["model", "split", "distributed", "MAE_mm", "MAPE_pct"]
        ),
        pd.DataFrame(ratios),
        pd.DataFrame(coefficients),
        pd.DataFrame(errors),
    )


def plot_models(ax, values: pd.DataFrame, *, markers: bool = True) -> None:
    """Show each regression and the network's run-to-run spread."""
    from experiments.plotting import COLORS

    for key, label, color in (
        ("shared", "Shared slope", COLORS[1]),
        ("interaction", "Interaction", "#008fe0"),
    ):
        if key in values:
            ax.plot(
                values.index,
                values[key],
                ls=":" if key == "shared" else "--",
                marker="o" if markers else None,
                color=color,
                mfc="white",
                mew=1.4,
                ms=6,
                lw=1.5,
                label=label,
                zorder=2,
            )
    runs = values[[f"NN {seed}" for seed in SEEDS]]
    ax.errorbar(
        values.index,
        runs.mean(axis=1),
        yerr=runs.std(axis=1),
        fmt="D",
        color=COLORS[3],
        ms=5,
        elinewidth=1.4,
        capsize=3,
        label=f"NN (mean ± 1 SD across {len(SEEDS)} seeds)",
        zorder=3,
    )
    ax.set_xlim(0.25, 1)


def model_legend(fig, overview, detail) -> None:
    """Use the detailed markers for models shown in both rows."""
    entries = {}
    for ax in (overview, detail):
        handles, labels = ax.get_legend_handles_labels()
        entries.update(zip(labels, handles, strict=True))
    fig.legend(
        list(entries.values()),
        list(entries),
        loc="outside lower center",
        ncol=len(entries),
        fontsize=10,
    )


def plot_ratios(ratios: pd.DataFrame) -> None:
    from matplotlib.ticker import PercentFormatter

    from experiments.plotting import plt, save, setup

    setup()
    fig, (curve, error) = plt.subplots(
        2, 1, figsize=(10, 6.6), sharex=True, layout="constrained"
    )
    fig.suptitle("Distributed vs. tip loading at equal total force")
    x = ratios.index.to_numpy()
    curve.plot(x, ratios.FEM, color="0.15", lw=1.8, label="FEM")
    curve.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    plot_models(curve, ratios, markers=False)
    curve.set_ylabel("Deflection ratio\n(distributed / tip)")
    residual = ratios.drop(columns=["FEM", "shared"]).sub(ratios.FEM, axis=0) * 100
    error.axhline(0, color="0.35", ls="--", lw=1.1)
    plot_models(error, residual)
    error.set(
        xlabel="Tip-to-root height ratio, r",
        ylabel="Ratio error vs. FEM\n(percentage points)",
        ylim=(-0.16, 0.26),
    )

    # Interpolate the interaction fit's zero crossings between held-out ratios.
    y = residual.interaction.to_numpy()
    crossings = [
        x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
        for i in np.flatnonzero(np.diff(np.signbit(y)))
    ]
    print("Interaction ratio error crosses zero at r =", crossings)
    for crossing in crossings:
        for ax in (curve, error):
            ax.axvline(crossing, color="0.4", ls="--", lw=1.2)
    for left, right in pairwise([0.25, *crossings, 1.0]):
        middle = (left + right) / 2
        direction = "overpredicts" if np.interp(middle, x, y) > 0 else "underpredicts"
        error.text(
            middle,
            0.95,
            f"Interaction\n{direction}",
            transform=error.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=10,
            color="0.23",
        )
    model_legend(fig, curve, error)
    save(fig, __file__, "load_ratio")


def plot_deflection_errors(errors: pd.DataFrame) -> None:
    from experiments.plotting import plt, save, setup

    setup()
    fig, axes = plt.subplots(
        2, 2, figsize=(10.5, 6.6), sharex=True, sharey="row", layout="constrained"
    )
    fig.suptitle("Tip deflection error at 19 unseen taper ratios")
    for load, title in enumerate(("Tip load", "Uniformly distributed load")):
        overview, detail = axes[:, load]
        values = errors.xs(load, level="is_distributed")
        overview.set_title(title)
        for ax in (overview, detail):
            ax.axhline(0, color="0.35", ls="--", lw=1.1)
        plot_models(overview, values, markers=False)
        plot_models(detail, values.drop(columns="shared"))
        detail.set_xlabel("Tip-to-root height ratio, r")
    axes[0, 0].set_ylabel("All models\nSigned error vs. FEM (%)")
    axes[1, 0].set_ylabel("Interaction and NN\nSigned error vs. FEM (%)")
    model_legend(fig, axes[0, 0], axes[1, 0])
    save(fig, __file__, "deflection_errors")


def main() -> None:
    torch.set_num_threads(1)
    grid = designs()
    check_mesh(grid)
    data = dataset(grid)
    scores, ratios, coefficients, errors = evaluate(data)
    print(coefficients.to_string(na_rep="omitted"))
    print("Mean metrics across runs (distributed = 0 for tip, 1 for uniform)")
    summary = scores.assign(model=scores.model.str.split().str[0])
    print(
        summary.groupby(["split", "distributed", "model"])[["MAE_mm", "MAPE_pct"]]
        .mean()
        .to_string()
    )
    print("Individual runs")
    print(scores.to_string(index=False))
    print(ratios.to_string())
    print(errors.to_string())
    plot_ratios(ratios)
    plot_deflection_errors(errors)


if __name__ == "__main__":
    main()
