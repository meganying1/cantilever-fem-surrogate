"""Compare model parity and controlled sweeps for rectangle-trained models."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from beam_design.dataset import DEFAULT_PATH, features_and_targets
from beam_design.ml.regression import fit, fit_linear, predict, predict_linear
from experiments.plotting import COLORS, save, setup


def main() -> None:
    setup()
    train = pd.read_csv(DEFAULT_PATH.with_stem(f"{DEFAULT_PATH.stem}_train"))
    val = pd.read_csv(DEFAULT_PATH.with_stem(f"{DEFAULT_PATH.stem}_validation"))
    features, actual = features_and_targets(val)
    models = {
        "Raw linear": predict_linear(features, fit_linear(train)),
        "Log-linear": predict(features, fit(train)),
    }
    units = [("Tip deflection", "mm", 1e3), ("Peak stress", "MPa", 1e-6)]
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.5), layout="constrained")

    for i, (name, unit, scale) in enumerate(units):
        y = actual.iloc[:, i].to_numpy() * scale
        low = min(0, *(model.iloc[:, i].min() * scale for model in models.values()))
        high = max(
            y.max(), *(model.iloc[:, i].max() * scale for model in models.values())
        )
        padding = (high - low) * 0.04
        ax = axs[i]
        ax.axhspan(low - padding, 0, color="#fbe6e0")
        ax.plot(
            [0, high + padding],
            [0, high + padding],
            "--",
            color="0.4",
            label="Perfect prediction",
        )
        for model_name, color, marker in [
            ("Raw linear", COLORS[1], "o"),
            ("Log-linear", COLORS[0], "o"),
        ]:
            p = models[model_name].iloc[:, i].to_numpy() * scale
            ax.scatter(
                y,
                p,
                alpha=0.75,
                s=20,
                edgecolors=color,
                facecolors="none" if model_name == "Log-linear" else color,
                marker=marker,
                label=model_name,
            )
        ax.set(
            xlim=(-padding, high + padding),
            ylim=(low - padding, high + padding),
            aspect="equal",
            xlabel=f"Analytical ({unit})",
            ylabel=f"Predicted ({unit})",
            title=name,
        )
    axs[0].legend(loc="upper left", fontsize=9)
    fig.suptitle(f"Validation predictions — {len(val)} rectangular beams")
    save(fig, __file__, "model_parity")
    sweeps(train)


def sweeps(train):
    # At constant height, changing width varies I without changing c.
    fig, axes = plt.subplots(
        2, 3, figsize=(12, 6.5), sharex="col", sharey="row", layout="constrained"
    )
    raw, log = fit_linear(train), fit(train)
    for j, (variable, lo, hi, label) in enumerate(
        [
            ("length_m", 0.15, 1, "Length (m)"),
            ("inertia_m4", 0.005, 0.05, "Second moment I (mm⁴)"),
            ("youngs_modulus_pa", 10e9, 200e9, "Young's modulus (GPa)"),
        ]
    ):
        v = np.linspace(lo, hi, 160)
        x = pd.DataFrame(
            {
                "length_m": 0.5,
                "inertia_m4": 0.02 * 0.012**3 / 12,
                "extreme_fiber_m": 0.006,
                "force_n": 10.0,
                "youngs_modulus_pa": 70e9,
            },
            index=range(len(v)),
        )
        x[variable] = v * 0.012**3 / 12 if j == 1 else v
        horizontal = x[variable] * [1, 1e12, 1e-9][j]
        exact = [
            x.force_n * x.length_m**3 / (3 * x.youngs_modulus_pa * x.inertia_m4),
            x.force_n * x.length_m * x.extreme_fiber_m / x.inertia_m4,
        ]
        pred = predict_linear(x, raw)
        logpred = predict(x, log)
        for i, scale in enumerate([1e3, 1e-6]):
            ax = axes[i, j]
            ax.plot(horizontal, exact[i] * scale, color="0.2", label="Analytical")
            ax.plot(
                horizontal, pred.iloc[:, i] * scale, color=COLORS[1], label="Raw linear"
            )
            ax.plot(
                horizontal,
                logpred.iloc[:, i] * scale,
                "o",
                markevery=12,
                mfc="none",
                color=COLORS[0],
                label="Log-linear",
            )
            if i:
                ax.set_xlabel(label)
            if j == 0:
                ax.set_ylabel(["Tip deflection (mm)", "Peak stress (MPa)"][i])
    for ax in axes[:, 0]:
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("Predicted responses when one input varies")
    save(fig, __file__, "feature_sweeps")


if __name__ == "__main__":
    main()
