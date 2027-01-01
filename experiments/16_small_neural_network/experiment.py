"""Compare three surrogates on validation beams and matched longer beams."""

import numpy as np
import pandas as pd
import torch

from beam_design.dataset import (
    DEFAULT_PATH,
    FEATURE_COLUMNS,
    MAX_DEFLECTION_RATIO,
    MIN_SLENDERNESS,
    TARGET_COLUMNS,
    features_and_targets,
    split_path,
)
from beam_design.ml import neural_network as nn
from beam_design.ml import regression
from beam_design.ml.evaluation import regression_metrics
from beam_design.ml.sections import coverage
from experiments.plotting import COLORS, plt, save, setup

LONG_LENGTH = 1.25
SEEDS = (0, 1, 2)


def paired_beams(
    training: pd.DataFrame, validation: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Start inside both feature hulls and vary only L within beam theory limits."""
    inside = coverage(training, validation, log=False).eq("inside hull")
    inside &= coverage(training, validation, log=True).eq("inside hull")
    if training.length_m.max() >= LONG_LENGTH:
        raise ValueError("New length must exceed all training lengths.")
    longer = at_length(validation.loc[inside], LONG_LENGTH)
    # Lengthening increases slenderness but can violate small deflection.
    longer = longer[longer.tip_deflection_m <= MAX_DEFLECTION_RATIO * LONG_LENGTH]
    return validation.loc[longer.index], longer


def at_length(rows: pd.DataFrame, length: float | np.ndarray) -> pd.DataFrame:
    """Recompute both analytical magnitudes, holding all other inputs fixed."""
    beam = rows.assign(length_m=length)
    beam["tip_deflection_m"] = (
        beam.force_n * length**3 / (3 * beam.youngs_modulus_pa * beam.inertia_m4)
    )
    beam["peak_stress_pa"] = (
        beam.force_n * length * beam.extreme_fiber_m / beam.inertia_m4
    )
    return beam


def train_networks(
    training: pd.DataFrame, validation: pd.DataFrame
) -> list[nn.FittedNeuralNetwork]:
    networks = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = nn.NeuralNetwork(len(FEATURE_COLUMNS), len(TARGET_COLUMNS), (32,))
        networks.append(
            nn.fit(
                model,
                training,
                validation,
                epochs=200,
                batch_size=32,
                learning_rate=0.001,
            )
        )
    return networks


def plot_losses(networks: list[nn.FittedNeuralNetwork]) -> None:
    setup()
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for label, attr in [
        ("Training", "training_losses"),
        ("Validation", "validation_losses"),
    ]:
        losses = np.array([getattr(net, attr) for net in networks])
        epochs = np.arange(1, losses.shape[1] + 1)
        (line,) = ax.plot(epochs, losses.mean(axis=0), label=label)
        ax.fill_between(
            epochs,
            losses.min(axis=0),
            losses.max(axis=0),
            color=line.get_color(),
            alpha=0.18,
        )
    ax.set(xlabel="Epoch", ylabel="Standardized MSE", xlim=(1, epochs[-1]))
    ax.set_title("Neural network learning curves")
    fig.legend(loc="outside lower center", ncol=2, fontsize=10)
    save(fig, __file__, "learning_curves")


def plot_length_sweep(
    training: pd.DataFrame,
    longer: pd.DataFrame,
    raw: regression.FittedRegression,
    log: regression.FittedRegression,
    networks: list[nn.FittedNeuralNetwork],
) -> None:
    """Select the beam by its analytical response, independently of model errors."""
    delta = longer.tip_deflection_m
    beam = longer.loc[[(delta - delta.median()).abs().idxmin()]]
    lower = max(training.length_m.min(), MIN_SLENDERNESS * beam.height_m.iloc[0])
    upper = training.length_m.max()
    lengths = np.linspace(lower, LONG_LENGTH, 301)
    sweep = at_length(
        beam.iloc[np.zeros(len(lengths), dtype=int)].reset_index(drop=True), lengths
    )
    x, actual = features_and_targets(sweep)
    linear = regression.predict(x, raw)
    logged = regression.predict(x, log)
    runs = [nn.predict(x, net) for net in networks]
    neural = sum(runs[1:], start=runs[0]) / len(runs)
    print("Length sweep, fixed beam at endpoint (SI)")
    print(beam.to_string(index=False))
    print("Max training length (m)", upper)
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")
    fig.suptitle("Predicted responses as beam length increases")
    for ax, target, scale, title, unit in zip(
        axes,
        TARGET_COLUMNS,
        (1e3, 1e-6),
        ("Tip deflection", "Peak stress"),
        ("mm", "MPa"),
        strict=True,
    ):
        ax.axvline(
            upper,
            color="0.45",
            linestyle="--",
            linewidth=1.2,
            label="Training limit",
        )
        ax.plot(lengths, actual[target] * scale, color="#292929", label="Analytical")
        ax.plot(lengths, linear[target] * scale, color=COLORS[1], label="Raw linear")
        ax.plot(
            lengths,
            logged[target] * scale,
            color="#008fe0",
            marker="o",
            markevery=(10, 20),
            mfc="white",
            mew=1.7,
            ms=6.5,
            zorder=3,
            linestyle="none",
            label="Log-linear",
        )
        # Individual runs reveal local decreases that can cancel in the mean.
        for i, run in enumerate(runs):
            ax.plot(
                lengths,
                run[target] * scale,
                color=COLORS[2],
                lw=1.1,
                alpha=0.5,
                label="NN runs" if i == 0 else None,
            )
        ax.plot(
            lengths,
            neural[target] * scale,
            color=COLORS[2],
            lw=2.3,
            label="NN mean",
        )
        ax.set(
            title=title,
            xlabel="Length (m)",
            ylabel="Deflection (mm)"
            if target == "tip_deflection_m"
            else "Stress (MPa)",
            xlim=(lower, LONG_LENGTH),
        )
        bottom = min(0, ax.get_ylim()[0])
        ax.set_ylim(bottom=bottom)
        ax.axhspan(bottom, 0, color="#fbe6e0", zorder=0)
        print(
            title,
            "decreasing intervals by seed and mean:",
            [int((df[target].diff() < 0).sum()) for df in [*runs, neural]],
        )
        print(
            f"{title} ({unit})",
            "at 1.25 m",
            [
                float(df[target].iloc[-1] * scale)
                for df in (actual, linear, logged, neural)
            ],
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles[1:] + handles[:1],
        labels[1:] + labels[:1],
        loc="outside lower center",
        ncol=6,
        columnspacing=1.5,
        fontsize=10,
    )
    save(fig, __file__, "length_extrapolation")


def main() -> None:
    training, validation = (
        pd.read_csv(split_path(DEFAULT_PATH, split))
        for split in ("train", "validation")
    )
    for data in (training, validation):
        values = data[FEATURE_COLUMNS + TARGET_COLUMNS].to_numpy()
        if not (np.isfinite(values) & (values > 0)).all():
            raise ValueError("Log-linear regression requires finite positive values.")

    original, longer = paired_beams(training, validation)
    raw = regression.fit(training, log_linear=False)
    log = regression.fit(training)
    networks = train_networks(training, validation)
    for label, rows in [
        ("Validation", validation),
        ("Inside both hulls (matched)", original),
        ("Longer", longer),
    ]:
        x, actual = features_and_targets(rows)
        predictions = {
            "Raw linear": regression.predict(x, raw),
            "Log-linear": regression.predict(x, log),
            **{
                f"NN seed {seed}": nn.predict(x, net)
                for seed, net in zip(SEEDS, networks, strict=True)
            },
        }
        errors = pd.DataFrame(
            {
                name: regression_metrics(actual, pred)["MAE (SI)"]
                for name, pred in predictions.items()
            }
        ).T
        errors = errors * [1e3, 1e-6]
        errors.columns = ["Deflection (mm)", "Stress (MPa)"]
        # Average errors across independent fits, not their predictions.
        errors.loc["NN mean"] = errors.loc[errors.index.str.startswith("NN")].mean()
        print(f"\n{label} ({len(rows)} beams) — MAE")
        print(errors.to_string(float_format="{:.5g}".format))
    plot_losses(networks)
    plot_length_sweep(training, longer, raw, log, networks)


if __name__ == "__main__":
    main()
