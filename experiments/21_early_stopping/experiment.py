"""How does patience affect training cost and validation error on paired loads?"""

from collections.abc import Iterable
from importlib import import_module

import pandas as pd
import torch

from beam_design.dataset import FEATURE_COLUMNS, TARGET_COLUMNS
from beam_design.ml import neural_network as nn
from beam_design.ml.evaluation import regression_metrics
from experiments.plotting import COLORS, plt, save, setup

loads = import_module("experiments.19_load_regression.experiment")
FEATURES = [*FEATURE_COLUMNS, loads.FLAG]
SEEDS = tuple(range(10))
EPOCHS = 200
PATIENCES = (5, 10, 20, 30, EPOCHS)
LOADS = ("Tip", "Uniform")
TARGETS = ("deflection (mm)", "stress (MPa)")


def simulate_early_stopping(
    validation_losses: list[float], patience: int
) -> tuple[int, int]:
    """Return the 1-based stopping and best epochs with min_delta=0."""
    if not validation_losses or patience < 1:
        raise ValueError("Expected a nonempty loss history and positive patience.")
    tracker = nn.EarlyStopping(patience=patience)
    for epoch, loss in enumerate(validation_losses, start=1):
        if tracker.update(epoch, loss):
            break
    return epoch, tracker.best_epoch


def validation_mae(
    validation: pd.DataFrame, fitted: nn.FittedNeuralNetwork
) -> dict[str, float]:
    """Score the current weights in physical units for each load."""
    predictions = nn.predict(validation[FEATURES], fitted)
    errors = {}
    for flag, load in enumerate(LOADS):
        rows = validation[validation[loads.FLAG] == flag]
        metrics = regression_metrics(rows[TARGET_COLUMNS], predictions.loc[rows.index])
        mae = metrics["MAE (SI)"] * loads.UNITS
        errors[f"{load} deflection (mm)"] = mae.tip_deflection_m
        errors[f"{load} stress (MPa)"] = mae.peak_stress_pa
    return errors


def train_seed(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    seed: int,
    *,
    epochs: int = EPOCHS,
) -> tuple[list[float], dict[int, dict[str, float]]]:
    """Train once and retain MAEs only at new validation MSE minima."""
    checkpoints: dict[int, dict[str, float]] = {}

    def on_epoch_end(epoch: int, fitted: nn.FittedNeuralNetwork) -> None:
        if epoch == fitted.best_epoch:
            checkpoints[epoch] = validation_mae(validation, fitted)

    torch.manual_seed(seed)
    fitted = nn.fit(
        nn.NeuralNetwork(len(FEATURES), len(TARGET_COLUMNS), (32, 32, 32)),
        training,
        validation,
        epochs=epochs,
        batch_size=32,
        learning_rate=0.001,
        feature_columns=FEATURES,
        patience=epochs,
        on_epoch_end=on_epoch_end,
    )
    return fitted.validation_losses, checkpoints


def evaluate(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    seeds: Iterable[int] = SEEDS,
) -> tuple[pd.DataFrame, dict[int, list[float]]]:
    loads.validate_paired_splits(training, validation)

    records = []
    histories = {}
    for seed in seeds:
        losses, checkpoints = train_seed(training, validation, seed)
        histories[seed] = losses
        full_best = min(losses)
        for patience in PATIENCES:
            stop, best = simulate_early_stopping(losses, patience)
            mse = losses[best - 1]
            records.append(
                {
                    "Seed": seed,
                    "Patience": patience,
                    "Stop": stop,
                    "Best": best,
                    "Saved (%)": 100 * (1 - stop / EPOCHS),
                    "MSE": mse,
                    "Missed MSE": mse - full_best,
                    **checkpoints[best],
                }
            )
    results = pd.DataFrame(records).set_index(["Patience", "Seed"]).sort_index()
    return results, histories


def report(results: pd.DataFrame) -> None:
    print("Validation scores at the selected checkpoints")
    print(results.to_string(float_format="{:.6g}".format))
    grouped = results.groupby(level="Patience")
    print("Means across seeds")
    print(grouped.mean().to_string(float_format="{:.6g}".format))
    print("Sample standard deviations across seeds")
    print(grouped.std().to_string(float_format="{:.6g}".format))
    print("Seeds that missed the full-run minimum")
    print(results["Missed MSE"].gt(0).groupby(level="Patience").sum().to_string())


def plot_tradeoff(results: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.axhline(0, color="0.3", linestyle="--", linewidth=1.1)
    for patience, scores in results.groupby(level="Patience"):
        full = patience == EPOCHS
        excess = scores["Missed MSE"]
        point = scores["Stop"].mean(), excess.mean()
        ax.scatter(*point, color=COLORS[1 if full else 0], s=55, zorder=3)
        label = (
            "Full run"
            if full
            else f"Patience {patience}\n{excess.gt(0).sum()}/{len(scores)} missed"
        )
        ax.annotate(
            label,
            point,
            xytext=({20: -12, 30: 12}.get(patience, 0), 10),
            textcoords="offset points",
            ha="center",
        )
    ax.set(
        title="Training cost and loss above the 200-epoch minimum",
        xlabel="Mean epochs trained",
        ylabel="Mean excess validation MSE",
        xlim=(0, EPOCHS + 20),
    )
    ax.margins(y=0.25)
    ax.set_ylim(bottom=-0.002)
    save(fig, __file__, "training_cost")


def plot_mae(results: pd.DataFrame) -> None:
    fig, axes = plt.subplots(
        2, 2, figsize=(10, 6.5), sharex=True, sharey="row", layout="constrained"
    )
    fig.suptitle("Validation MAE difference (early stopping minus full-run best)")
    for col, load in enumerate(LOADS):
        axes[0, col].set_title(("Tip load", "Uniformly distributed load")[col])
        axes[1, col].set_xlabel("Patience (epochs)")
        for row, target in enumerate(TARGETS):
            ax = axes[row, col]
            scores = results[f"{load} {target}"].unstack("Seed")
            changes = scores.drop(EPOCHS) - scores.loc[EPOCHS]
            ax.axhline(0, color="0.3", linestyle="--", linewidth=1.1)
            ax.errorbar(
                range(len(changes)),
                changes.mean(axis=1),
                yerr=changes.std(axis=1, ddof=1),
                fmt="o",
                color=COLORS[0],
                markersize=6,
                elinewidth=1.4,
                capsize=3,
                label=f"Mean ± 1 SD across {len(changes.columns)} seeds",
                zorder=3,
            )
            ax.set_xticks(range(len(changes)), changes.index)
            ax.set_xlim(-0.5, len(changes) - 0.5)
            ax.margins(y=0.12)
            if col == 0:
                ax.set_ylabel(
                    ("Change in deflection MAE (mm)", "Change in stress MAE (MPa)")[row]
                )
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center")
    save(fig, __file__, "validation_mae")


def plot_example(losses: list[float]) -> None:
    """Zoom in on the patience-10 decision that motivated this experiment."""
    stop, best = simulate_early_stopping(losses, 10)
    curve = pd.Series(losses, index=range(1, len(losses) + 1))
    full_best = int(curve.argmin()) + 1
    window = slice(max(1, best - 15), full_best + 15)
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    ax.axvspan(stop, curve.loc[window].index[-1], color=COLORS[0], alpha=0.07)
    ax.plot(curve.loc[window], color=COLORS[0], linewidth=1.2, label="Validation MSE")
    ax.step(
        curve.loc[window].index,
        curve.cummin().loc[window],
        where="post",
        color=COLORS[1],
        label="Best so far",
    )
    ax.axvline(stop, color="0.3", linestyle="--", label=f"Patience 10 stops at {stop}")
    ax.scatter(
        [best, full_best], curve.loc[[best, full_best]], color=COLORS[1], zorder=3
    )
    for epoch, label in [(best, "Best before stop"), (full_best, "Full-run best")]:
        ax.annotate(
            f"{label} ({epoch})",
            (epoch, curve[epoch]),
            xytext=(0, -17),
            textcoords="offset points",
            ha="center",
            fontsize=10,
        )
    ax.margins(x=0, y=0.17)
    ax.set(
        title="Early stopping misses a later improvement (seed 0)",
        xlabel="Epoch",
        ylabel="Standardized validation MSE",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    save(fig, __file__, "patience_example")


def main() -> None:
    torch.set_num_threads(1)
    results, histories = evaluate(*loads.load_splits())
    report(results)
    setup()
    plot_example(histories[0])
    plot_tradeoff(results)
    plot_mae(results)


if __name__ == "__main__":
    main()
