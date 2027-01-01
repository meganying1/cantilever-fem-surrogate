"""Does sharing a network across two load types increase validation MAE?"""

from collections.abc import Iterable
from importlib import import_module
from math import ceil
from typing import cast

import pandas as pd
import torch

from beam_design.dataset import FEATURE_COLUMNS, TARGET_COLUMNS
from beam_design.ml import neural_network as nn
from beam_design.ml.evaluation import regression_metrics
from experiments.plotting import COLORS, plt, save, setup

loads = import_module("experiments.19_load_regression.experiment")
CURVE_DEPTH = 3
BATCH_SIZE = 32
DEPTHS = (1, 2, 3, 4)
SEEDS = tuple(range(10))
LOADS = ("Tip", "Uniform")
LOAD_TITLES = {"Tip": "Tip load", "Uniform": "Uniformly distributed load"}
SHARED_EQUAL_UPDATES = "Shared, equal updates"
SHARED_EQUAL_EPOCHS = "Shared, equal epochs"
SEPARATE = "Separate"
METRICS = ["Deflection (mm)", "Stress (MPa)"]


def loss_by_load(data: pd.DataFrame, fitted: nn.FittedNeuralNetwork) -> pd.Series:
    """Measure both targets at fixed weights using the shared training scales."""
    predicted = nn.predict(data[fitted.feature_means.index], fitted)
    residuals = (predicted - data[TARGET_COLUMNS]) / fitted.target_stds
    return residuals.pow(2).mean(axis=1).groupby(data[loads.FLAG]).mean()


def score_run(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    depth: int,
    seed: int,
    *,
    epochs: int,
    history: list[tuple[int, int, str, str, float]] | None = None,
) -> list[tuple[int, int, str, str, float, float]]:
    """Compare each specialist with the shared network at two training budgets."""
    records: list[tuple[int, int, str, str, float, float]] = []

    def record_errors(
        valid: pd.DataFrame, fitted: nn.FittedNeuralNetwork, name: str
    ) -> None:
        predictions = nn.predict(valid[fitted.feature_means.index], fitted)
        for load, rows in valid.groupby(loads.FLAG):
            metrics = regression_metrics(
                rows[TARGET_COLUMNS], predictions.loc[rows.index]
            )
            mae = metrics["MAE (SI)"] * loads.UNITS
            records.append(
                (
                    depth,
                    seed,
                    LOADS[cast(int, load)],
                    name,
                    mae.tip_deflection_m,
                    mae.peak_stress_pa,
                )
            )

    def on_epoch_end(epoch: int, fitted: nn.FittedNeuralNetwork) -> None:
        if history is not None and depth == CURVE_DEPTH:
            for split, data in (("Training", training), ("Validation", validation)):
                for flag, mse in loss_by_load(data, fitted).items():
                    history.append((seed, epoch, LOADS[cast(int, flag)], split, mse))
        if epoch == epochs // 2:
            record_errors(validation, fitted, SHARED_EQUAL_UPDATES)

    for flag in (0, 1, None):
        if flag is None:
            train, valid = training, validation
            columns = [*FEATURE_COLUMNS, loads.FLAG]
        else:
            train = training[training[loads.FLAG] == flag]
            valid = validation[validation[loads.FLAG] == flag]
            columns = FEATURE_COLUMNS

        torch.manual_seed(seed)
        model = nn.NeuralNetwork(len(columns), len(TARGET_COLUMNS), (32,) * depth)
        fitted = nn.fit(
            model,
            train,
            valid,
            epochs=epochs,
            batch_size=BATCH_SIZE,
            learning_rate=0.001,
            feature_columns=columns,
            on_epoch_end=on_epoch_end if flag is None else None,
        )
        name = SHARED_EQUAL_EPOCHS if flag is None else SEPARATE
        record_errors(valid, fitted, name)
    return records


def evaluate(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    depths: Iterable[int] = DEPTHS,
    seeds: Iterable[int] = SEEDS,
    epochs: int = 200,
    history: list[tuple[int, int, str, str, float]] | None = None,
) -> pd.DataFrame:
    train_tip, _, _ = loads.validate_paired_splits(training, validation)
    separate_steps = epochs * ceil(len(train_tip) / BATCH_SIZE)
    shared_steps = (epochs // 2) * ceil(len(training) / BATCH_SIZE)
    if epochs < 2 or separate_steps != shared_steps:
        raise ValueError(
            "Halving shared epochs must match the specialist update count."
        )
    records = []
    for depth in depths:
        for seed in seeds:
            records.extend(
                score_run(
                    training, validation, depth, seed, epochs=epochs, history=history
                )
            )
    return pd.DataFrame(records, columns=["Depth", "Seed", "Load", "Model", *METRICS])


def paired_differences(
    errors: pd.DataFrame, *, seeds: Iterable[int] = SEEDS
) -> dict[str, pd.DataFrame]:
    """Subtract the matching separate MAE for every depth, load and seed."""
    paired = errors.set_index(["Depth", "Load", "Seed", "Model"])[METRICS].unstack(
        "Model"
    )
    if (
        set(paired.columns.levels[1])
        != {SEPARATE, SHARED_EQUAL_UPDATES, SHARED_EQUAL_EPOCHS}
        or paired.isna().any().any()
    ):
        raise ValueError("Each depth, load and seed needs all three scores.")
    expected = set(seeds)
    for (depth, load), group in paired.groupby(level=["Depth", "Load"]):
        actual = set(group.index.get_level_values("Seed"))
        if actual != expected:
            raise ValueError(
                f"Unexpected seeds for depth {depth}, {load}. "
                f"Missing {sorted(expected - actual)}, extra {sorted(actual - expected)}."
            )
    baseline = paired.xs(SEPARATE, axis=1, level="Model")
    return {
        name: paired.xs(name, axis=1, level="Model") - baseline
        for name in (SHARED_EQUAL_UPDATES, SHARED_EQUAL_EPOCHS)
    }


def report(errors: pd.DataFrame, differences: dict[str, pd.DataFrame]) -> None:
    print("Validation MAE by run")
    print(errors.to_string(index=False, float_format="{:.5f}".format))
    print("Mean validation MAE across seeds")
    print(
        errors.groupby(["Depth", "Load", "Model"], sort=False)[METRICS]
        .mean()
        .to_string(float_format="{:.5f}".format)
    )
    for name, delta in differences.items():
        print(f"{name} minus separate MAE, mean across seeds")
        print(
            delta.groupby(level=["Depth", "Load"])
            .mean()
            .to_string(float_format="{:+.5f}".format)
        )
        print("Seeds with higher shared MAE")
        print(delta.gt(0).groupby(level=["Depth", "Load"]).sum().to_string())


def plot_differences(differences: dict[str, pd.DataFrame]) -> None:
    """Show seed variation and mean differences on common scales within each target."""
    setup()
    fig, axes = plt.subplots(
        2, 2, figsize=(10, 7), sharex=True, sharey="row", layout="constrained"
    )
    fig.suptitle("Effect of sharing a network on prediction error")
    for col, load in enumerate(LOADS):
        axes[0, col].set_title(LOAD_TITLES[load])
        axes[1, col].set_xlabel("Hidden layers")
        for row, target in enumerate(METRICS):
            ax = axes[row, col]
            ax.axhline(0, color="0.3", linestyle="--", linewidth=1.1)
            for name, label, color, offset in (
                (SHARED_EQUAL_UPDATES, "Equal updates", COLORS[0], -0.09),
                (SHARED_EQUAL_EPOCHS, "Equal epochs", COLORS[1], 0.09),
            ):
                values = (
                    differences[name].xs(load, level="Load")[target].unstack("Seed")
                )
                ax.errorbar(
                    values.index + offset,
                    values.mean(axis=1),
                    yerr=values.std(axis=1, ddof=1),
                    fmt="o",
                    color=color,
                    markersize=6,
                    elinewidth=1.4,
                    capsize=3,
                    label=label,
                    zorder=3,
                )
            ax.set(xticks=DEPTHS, xlim=(0.5, max(DEPTHS) + 0.5))
            if col == 0:
                quantity, unit = target.split()
                ax.set_ylabel(f"Change in {quantity.lower()} MAE {unit}")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        title="Shared minus separate MAE  (mean ± 1 SD across 10 seeds)",
        title_fontsize=10,
    )
    save(fig, __file__, "sharing_effect")


def plot_learning_curves(
    history: list[tuple[int, int, str, str, float]],
) -> None:
    """Compare training and validation at the same epoch for each load."""
    losses = pd.DataFrame(history, columns=["Seed", "Epoch", "Load", "Split", "MSE"])
    means = (
        losses.groupby(["Epoch", "Load", "Split"])["MSE"]
        .mean()
        .unstack(["Load", "Split"])
    )
    midpoint = means.index.max() // 2
    print(f"Mean standardized MSE for {CURVE_DEPTH} hidden layers")
    print(means.loc[[midpoint, means.index.max()]].to_string())

    setup()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, layout="constrained")
    fig.suptitle(f"Shared network learning curves with {CURVE_DEPTH} hidden layers")
    for ax, load in zip(axes, LOADS, strict=True):
        ax.axvline(midpoint, color="0.4", linestyle="--", linewidth=1)
        for split, color in zip(("Training", "Validation"), COLORS[:2], strict=True):
            curve = means[load, split]
            ax.plot(curve.index, curve, label=split, color=color)
            ax.scatter(
                [midpoint, curve.index[-1]],
                [curve.loc[midpoint], curve.iloc[-1]],
                s=30,
                color=color,
                zorder=3,
            )
        ax.set(
            title=LOAD_TITLES[load],
            xlabel="Epoch",
            ylabel="Standardized MSE",
            ylim=(0, None),
        )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, __file__, "learning_curves")


def main() -> None:
    torch.set_num_threads(1)
    history = []
    errors = evaluate(*loads.load_splits(), history=history)
    differences = paired_differences(errors)
    report(errors, differences)
    plot_differences(differences)
    plot_learning_curves(history)


if __name__ == "__main__":
    main()
