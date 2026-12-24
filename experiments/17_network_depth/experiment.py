"""Test whether adding hidden layers improves validation and longer-beam MAE."""

from importlib import import_module

import numpy as np
import pandas as pd
import torch

from beam_design.dataset import (
    DEFAULT_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    features_and_targets,
)
from beam_design.ml import neural_network as nn
from beam_design.ml.evaluation import regression_metrics
from experiments.plotting import COLORS, plt, save, setup

# Numbered experiment folders require a dynamic import. Reuse the exact paired
# comparison from Experiment 16, which already reports the one-layer baseline.
baseline = import_module("experiments.16_small_neural_network.experiment")
DEPTHS = (2, 3, 4)
WIDTH = 32
SEEDS = (0, 1, 2)

# Experiment 16's printed per-seed MAEs (seeds 0, 1, 2), in physical units.
# Use these only in the plot so the training loop still fits nine models.
ONE_LAYER_MAE = {
    "Validation": {
        "Deflection (mm)": (3.4009, 3.2574, 3.2118),
        "Stress (MPa)": (13.020, 12.460, 12.534),
    },
    "Interpolation": {
        "Deflection (mm)": (2.3464, 2.3364, 2.1901),
        "Stress (MPa)": (5.992, 6.2823, 5.8842),
    },
    "Extrapolation": {
        "Deflection (mm)": (16.476, 16.616, 16.900),
        "Stress (MPa)": (17.244, 14.963, 15.510),
    },
}


def main():
    training, validation = (
        pd.read_csv(DEFAULT_PATH.with_stem(f"{DEFAULT_PATH.stem}_{split}"))
        for split in ("train", "validation")
    )
    original, longer = baseline.paired_beams(training, validation)
    groups = {
        "Validation": validation,
        "Interpolation": original,
        "Extrapolation": longer,
    }
    records = []
    histories = {depth: [] for depth in DEPTHS}
    for depth in DEPTHS:
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = nn.NeuralNetwork(
                len(FEATURE_COLUMNS), len(TARGET_COLUMNS), (WIDTH,) * depth
            )
            fitted = nn.fit(
                model,
                training,
                validation,
                epochs=200,
                batch_size=32,
                learning_rate=0.001,
            )
            histories[depth].append((fitted.training_losses, fitted.validation_losses))
            params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            for group, rows in groups.items():
                x, actual = features_and_targets(rows)
                mae = regression_metrics(actual, nn.predict(x, fitted))["MAE (SI)"]
                records.append(
                    {
                        "Group": group,
                        "Depth": depth,
                        "Parameters": params,
                        "Seed": seed,
                        "Deflection (mm)": mae["tip_deflection_m"] * 1e3,
                        "Stress (MPa)": mae["peak_stress_pa"] * 1e-6,
                    }
                )

    # Score each trained model separately so averaging cannot cancel signed errors.
    errors = pd.DataFrame(records).set_index(["Group", "Depth", "Parameters", "Seed"])
    print("MAE per run")
    print(errors.to_string(float_format="{:.5g}".format))
    print("Mean MAE across seeds")
    print(
        errors.groupby(level=["Group", "Depth", "Parameters"], sort=False)
        .mean()
        .sort_index()
        .to_string(float_format="{:.5g}".format)
    )

    setup()
    plot_losses(histories)
    plot_errors(errors.sort_index())


def plot_losses(histories):
    """Use identical axes and the seed ranges from Experiment 16."""
    fig, axes = plt.subplots(
        1, len(DEPTHS), figsize=(11.5, 4.3), sharey=True, layout="constrained"
    )
    fig.suptitle("Neural network learning curves by depth")
    for ax, depth in zip(axes, DEPTHS, strict=True):
        # Each run contributes training and validation histories in epoch order.
        runs = np.asarray(histories[depth])
        epochs = np.arange(1, runs.shape[-1] + 1)
        for i, label in enumerate(("Training", "Validation")):
            values = runs[:, i, :]
            mean = values.mean(axis=0)
            ax.fill_between(
                epochs,
                values.min(axis=0),
                values.max(axis=0),
                color=COLORS[i],
                alpha=0.18,
            )
            ax.plot(epochs, mean, label=label, color=COLORS[i])
            if label == "Validation":
                best = mean.argmin()
                ax.scatter(
                    epochs[best],
                    mean[best],
                    marker="D",
                    s=48,
                    color=COLORS[1],
                    edgecolors="white",
                    linewidths=1,
                    zorder=4,
                    label="Minimum mean validation MSE",
                )
                print(
                    f"{depth} layers: minimum mean validation MSE {mean[best]:.5f} at epoch {epochs[best]}"
                )
            print(
                depth, label, "mean MSE at epochs 100, 150, 200:", mean[[99, 149, 199]]
            )
        ax.set(
            title=f"{depth} hidden layers",
            xlabel="Epoch",
            xlim=(1, epochs[-1] + 6),
        )
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("Standardized MSE")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        fontsize=10,
    )
    save(fig, __file__, "learning_curves")


def plot_errors(errors):
    """Keep the three seeds at the same depth and distinguish the mean by shape."""
    groups = {
        "Validation": "Validation (200 beams)",
        "Interpolation": "Interpolation (84 beams)",
        "Extrapolation": "Extrapolation (84 beams)",
    }
    fig, axes = plt.subplots(
        2, 3, figsize=(11.5, 6.5), sharex=True, layout="constrained"
    )
    fig.suptitle("Prediction error by network depth")
    for col, (group, title) in enumerate(groups.items()):
        axes[0, col].set_title(title)
        axes[1, col].set_xlabel("Hidden layers")
        for row, target in enumerate(errors.columns):
            ax = axes[row, col]
            values = (
                errors.loc[group, target]
                .unstack("Seed")
                .droplevel("Parameters")
                .loc[list(DEPTHS)]
            )
            values.loc[1] = ONE_LAYER_MAE[group][target]
            values = values.sort_index()
            for seed in SEEDS:
                ax.scatter(
                    values.index,
                    values[seed],
                    s=30,
                    color=COLORS[0],
                    alpha=0.7,
                    label="Individual run" if seed == SEEDS[0] else None,
                )
            ax.scatter(
                values.index,
                values.mean(axis=1),
                marker="D",
                facecolors="none",
                edgecolors=COLORS[1],
                linewidths=1.8,
                s=95,
                label="Mean of three runs",
            )
            ax.set(xticks=values.index, xlim=(0.55, max(DEPTHS) + 0.45))
            ax.margins(y=0.15)
            if col == 0:
                ax.set_ylabel(("Deflection MAE (mm)", "Stress MAE (MPa)")[row])
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        fontsize=10,
    )
    save(fig, __file__, "depth_errors")


if __name__ == "__main__":
    main()
