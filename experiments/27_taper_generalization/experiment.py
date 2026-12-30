"""Does enforcing cubic length scaling help at previously unseen taper ratios?"""

from importlib import import_module
from itertools import pairwise
from typing import cast

import numpy as np
import pandas as pd
import torch

from beam_design import analytical
from beam_design.ml import neural_network as nn
from beam_design.ml import regression
from beam_design.ml.evaluation import validate_predictions
from beam_design.ml.preprocessing import positive_log

base = import_module("experiments.26_fem_surrogate.experiment")
TARGET = base.TARGET
SCALE = base.LOAD.force_n / (base.MATERIAL.youngs_modulus * base.ROOT.inertia)


def designs() -> pd.DataFrame:
    """Keep Experiment 26 intact and add only test rows at adjacent midpoints."""
    original = base.designs()
    ratios = np.sort(original.height_ratio.unique())
    midpoints = (ratios[1:] + ratios[:-1]) / 2
    lengths = original.loc[
        original.split.isin(["familiar", "longer"]), ["length_m", "split"]
    ].drop_duplicates()
    unseen = lengths.merge(pd.DataFrame({"height_ratio": midpoints}), how="cross")
    return pd.concat(
        [original.assign(taper="seen"), unseen.assign(taper="unseen")],
        ignore_index=True,
    )


def dataset() -> pd.DataFrame:
    data = designs()
    data[TARGET] = [
        base.fem_tip(base.make_beam(length, ratio))
        for length, ratio in data[base.FEATURES].itertuples(index=False, name=None)
    ]
    return data


def scale(data: pd.DataFrame) -> pd.Series:
    return SCALE * data.length_m**3


def network_prediction(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    *,
    reduced: bool,
    seed: int,
    epochs: int,
) -> pd.DataFrame:
    features = ["height_ratio"] if reduced else base.FEATURES
    target = "g" if reduced else TARGET

    def prepare(data: pd.DataFrame) -> pd.DataFrame:
        if reduced:
            data = data.assign(g=data[TARGET] / scale(data))
        return positive_log(data[[*features, target]])

    torch.manual_seed(seed)
    fitted = nn.fit(
        nn.NeuralNetwork(len(features), 1, (32, 32, 32)),
        prepare(train),
        prepare(valid),
        epochs=epochs,
        batch_size=128,
        learning_rate=0.001,
        feature_columns=features,
        target_columns=[target],
    )
    logged = nn.predict(positive_log(test[features]), fitted)
    predicted = cast(pd.DataFrame, np.exp(logged))
    if reduced:
        return (predicted["g"] * scale(test)).to_frame(TARGET)
    return predicted


def evaluate(
    data: pd.DataFrame, *, epochs: int = 200, seeds: tuple[int, ...] = (0, 1, 2)
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, regression.FittedRegression]:
    train = data.loc[data.split == "training"]
    valid = data.loc[data.split == "validation"]
    test = data.loc[data.split.isin(["familiar", "longer"])]
    baseline = regression.fit(
        train, feature_columns=base.FEATURES, target_columns=[TARGET]
    )
    rows = []
    by_length = []
    taper_predictions = {}
    unseen = test[test.taper == "unseen"]

    def score(name: str, seed: int | None, prediction: pd.DataFrame) -> None:
        validate_predictions(test[[TARGET]], prediction)
        if name in ("taper-log-linear", "taper-only"):
            # Remove length scaling before combining repeated test ratios.
            factors = prediction.loc[unseen.index, TARGET] / scale(unseen)
            key = "regression" if seed is None else f"seed {seed}"
            taper_predictions[key] = factors.groupby(unseen.height_ratio).mean()
        error = (prediction[TARGET] - test[TARGET]).abs()
        metrics = pd.DataFrame(
            {"MAE_mm": error * 1000, "MAPE_pct": 100 * error / test[TARGET]}
        )
        grouped = metrics.groupby([test.taper, test.length_m]).mean().reset_index()
        by_length.append(grouped.assign(model=name, seed=seed))
        for (lengths, taper), group in test.groupby(["split", "taper"]):
            absolute = error.loc[group.index]
            rows.append(
                (
                    lengths,
                    taper,
                    name,
                    seed,
                    len(group),
                    absolute.mean() * 1000,
                    (absolute / group[TARGET]).mean() * 100,
                )
            )

    original = regression.predict(test[base.FEATURES], baseline)
    score("log-linear", None, original)
    taper_fit = regression.fit(
        train.assign(g=train[TARGET] / scale(train)),
        feature_columns=["height_ratio"],
        target_columns=["g"],
    )
    g = regression.predict(test[["height_ratio"]], taper_fit)["g"]
    reconstructed = (g * scale(test)).to_frame(TARGET)
    score("taper-log-linear", None, reconstructed)
    print(
        f"Full log-linear length exponent: {baseline.weights.loc['length_m', TARGET]:.12f}"
    )
    print(
        f"Taper exponents (full, taper-only): {baseline.weights.loc['height_ratio', TARGET]:.12f}, {taper_fit.weights.loc['height_ratio', 'g']:.12f}"
    )
    print(
        f"Max regression difference (mm): {(original[TARGET] - reconstructed[TARGET]).abs().max() * 1000:.4g}"
    )
    for seed in seeds:
        for reduced, name in [(False, "original"), (True, "taper-only")]:
            score(
                name,
                seed,
                network_prediction(
                    train, valid, test, reduced=reduced, seed=seed, epochs=epochs
                ),
            )
    scores = pd.DataFrame(
        rows, columns=["lengths", "taper", "model", "seed", "n", "MAE_mm", "MAPE_pct"]
    )

    return (
        scores,
        pd.concat(by_length, ignore_index=True),
        pd.DataFrame(taper_predictions),
        taper_fit,
    )


def plot_errors(by_length: pd.DataFrame, limit: float) -> None:
    from matplotlib.ticker import FuncFormatter

    from experiments.plotting import COLORS, plt, save, setup

    setup()
    fig, axes = plt.subplots(
        1, 2, figsize=(10.5, 4.6), sharex=True, layout="constrained"
    )
    fig.suptitle("Tip deflection error at 19 unseen taper ratios")
    subset = by_length[by_length.taper == "unseen"]
    for ax, metric, label, ticks in zip(
        axes,
        ["MAE_mm", "MAPE_pct"],
        ["MAE (mm)", "MAPE (%)"],
        [
            [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3],
            [0.03, 0.1, 0.3, 1, 3, 10],
        ],
        strict=True,
    ):
        ax.set_ylabel(label + ", log scale")
        reference = subset[subset.model == "log-linear"]
        reduced = subset[subset.model == "taper-log-linear"]
        if not np.allclose(reference[metric], reduced[metric], rtol=1e-7, atol=1e-9):
            raise ValueError("Regression results differ. Plot the two fits separately.")
        ax.scatter(
            reference.length_m,
            reference[metric],
            facecolors="white",
            edgecolors="#008fe0",
            linewidths=1.4,
            s=36,
            zorder=4,
            label="Both log-linear fits",
        )
        for model, label, color, marker in [
            ("original", "Original NN", COLORS[2], "o"),
            ("taper-only", "Taper-only NN", COLORS[3], "D"),
        ]:
            runs = subset[subset.model == model].groupby("length_m")[metric]
            means = runs.mean()
            ax.errorbar(
                means.index,
                means,
                yerr=runs.std(ddof=1),
                fmt=marker,
                color=color,
                markersize=5,
                elinewidth=1.4,
                capsize=2.5,
                label=label,
                zorder=3,
            )
        ax.axvline(
            limit, color="0.4", ls="--", lw=1.2, label=f"Training limit ({limit:.2f} m)"
        )
        ax.set(
            xlabel="Length (m)",
            yscale="log",
            xticks=[0.35, 0.45, 0.55, 0.65, 0.70, 0.75, 0.8],
        )
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.minorticks_off()

    handles, labels = axes[0].get_legend_handles_labels()
    order = [0, 2, 3, 1]
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="outside lower center",
        ncol=4,
        fontsize=10,
        title="Network means ± 1 SD across 3 seeds",
        title_fontsize=10,
    )
    save(fig, __file__, "taper_errors")


def theoretical_g(ratio: float, length: float) -> float:
    """Remove the dimensional scale from independently integrated deflection."""
    beam = base.make_beam(length, ratio)
    return analytical.tip_deflection(beam, base.MATERIAL, base.LOAD) / (
        SCALE * length**3
    )


def plot_log_taper(
    train: pd.DataFrame, predictions: pd.DataFrame, fitted: regression.FittedRegression
) -> None:
    from matplotlib.lines import Line2D

    from experiments.plotting import COLORS, plt, save, setup

    grid = np.geomspace(train.height_ratio.min(), train.height_ratio.max(), 301)
    length = float(train.length_m.min())
    theory = np.array([theoretical_g(float(r), length) for r in grid])
    reference = pd.Series(
        [theoretical_g(float(r), length) for r in predictions.index],
        index=predictions.index,
    )
    errors = 100 * (predictions.div(reference, axis=0) - 1)
    runs = errors.drop(columns="regression")
    print(
        pd.DataFrame(
            {
                "Regression (%)": errors.regression,
                **{f"{name} (%)": runs[name] for name in runs},
                "NN mean (%)": runs.mean(axis=1),
                "NN SD (pp)": runs.std(axis=1),
            }
        ).to_string()
    )
    setup()
    fig, (curve, residual) = plt.subplots(
        2,
        1,
        figsize=(10, 6.6),
        sharex=True,
        height_ratios=(1, 1.08),
        layout="constrained",
    )
    fig.suptitle("Taper-only predictions compared with beam theory")
    x = np.log(grid)
    log_ratios = np.log(predictions.index.to_numpy())
    logs = positive_log(predictions)
    fit_g = regression.predict(pd.DataFrame({"height_ratio": grid}), fitted)[
        "g"
    ].to_numpy()
    fit_error = 100 * (fit_g / theory - 1)
    # Locate the sign changes between adjacent samples of the fitted curve.
    changes = np.flatnonzero(np.diff(np.signbit(fit_error)))
    crossings = [
        x[i] - fit_error[i] * (x[i + 1] - x[i]) / (fit_error[i + 1] - fit_error[i])
        for i in changes
    ]
    print("Regression crosses theory at r =", np.exp(crossings))
    edges = [x[0], *crossings, x[-1]]
    for ax in (curve, residual):
        for crossing in crossings:
            ax.axvline(crossing, color="0.4", ls="--", lw=1.2)
    for left, right in pairwise(edges):
        middle = (left + right) / 2
        above = np.interp(middle, x, fit_error) > 0
        residual.text(
            middle,
            0.94,
            "Regression\noverpredicts" if above else "Regression\nunderpredicts",
            transform=residual.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=10,
            color="0.23",
        )
    (theory_line,) = curve.plot(
        x, np.log(theory), color="0.15", lw=1.8, label="Beam theory"
    )
    curve.plot(x, np.log(fit_g), color="#008fe0", lw=1.6, ls="--")
    curve.scatter(
        log_ratios,
        logs.drop(columns="regression").mean(axis=1),
        marker="D",
        color=COLORS[3],
        s=22,
        zorder=3,
    )
    curve.set(ylabel=r"$\ln g(r)$", xlim=(x[0], x[-1]))
    ratio_axis = curve.secondary_xaxis("top")
    ticks = np.array([0.25, *np.exp(crossings), 0.5, 0.65, 1.0])
    ratio_axis.set_xticks(np.log(ticks), [f"{r:.2f}" for r in ticks])
    ratio_axis.set_xlabel("Tip-to-root height ratio, r")
    residual.axhline(0, color="0.35", ls="--", lw=1.1)
    residual.plot(x, fit_error, color="#008fe0", ls="--", lw=1.5)
    network = residual.errorbar(
        log_ratios,
        runs.mean(axis=1),
        yerr=runs.std(axis=1, ddof=1),
        fmt="D",
        color=COLORS[3],
        markersize=5,
        elinewidth=1.4,
        capsize=3,
        label=f"Taper-only NN (mean ± 1 SD across {runs.shape[1]} seeds)",
        zorder=3,
    )
    residual.scatter(
        log_ratios,
        errors.regression,
        facecolors="white",
        edgecolors="#008fe0",
        s=36,
        linewidths=1.4,
        label="Log-linear",
        zorder=4,
    )
    residual.set(
        xlabel=r"Log height ratio, $\ln r$",
        ylabel="Signed error vs. theory (%)",
        ylim=(-1.35, 2.65),
        xticks=[-1.2, -1, -0.8, -0.6, -0.4, -0.2, 0],
    )
    fit = Line2D(
        [],
        [],
        marker="o",
        mfc="white",
        mew=1.4,
        color="#008fe0",
        ls="--",
        label="Log-linear",
    )
    fig.legend(
        handles=[theory_line, fit, network],
        loc="outside lower center",
        ncol=3,
        fontsize=10,
    )
    save(fig, __file__, "log_taper")


def main() -> None:
    torch.set_num_threads(1)
    data = dataset()
    worst = base.check_mesh()
    for ratio in data.loc[data.taper == "unseen", "height_ratio"].unique():
        beam = base.make_beam(0.79, ratio)
        reference = analytical.tip_deflection(beam, base.MATERIAL, base.LOAD)
        for elements in (base.ELEMENTS, 2 * base.ELEMENTS):
            error = abs(base.fem_tip(beam, elements) / reference - 1)
            if not error < 1e-5:
                raise ValueError(
                    f"Mesh check failed at {ratio=}, {elements=}, {error=}"
                )
            worst = max(worst, error)
    print(f"Maximum relative mesh check error: {worst:.3g}")
    scores, by_length, taper_predictions, taper_fit = evaluate(data)
    plot_log_taper(data.loc[data.split == "training"], taper_predictions, taper_fit)
    plot_errors(by_length, data.loc[data.split == "training", "length_m"].max())
    print(
        by_length[by_length.taper == "unseen"]
        .groupby(["length_m", "model"])[["MAE_mm", "MAPE_pct"]]
        .mean()
        .to_string()
    )
    print(scores.to_string(index=False))
    print(
        scores.groupby(["lengths", "taper", "model", "n"])[
            ["MAE_mm", "MAPE_pct"]
        ].mean()
    )


if __name__ == "__main__":
    main()
