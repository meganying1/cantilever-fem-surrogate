"""Evaluate fresh rectangular beams across progressively longer length intervals."""

from collections.abc import Callable
from itertools import pairwise

import numpy as np
import pandas as pd

from beam_design.dataset import (
    DEFAULT_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    features_and_targets,
    sample_candidates,
    split_path,
    valid_designs,
)
from beam_design.ml import regression
from beam_design.ml.evaluation import regression_metrics
from beam_design.ml.sections import coverage
from experiments.plotting import COLORS, plt, save, setup

EDGES = (0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
BANDS = list(pairwise(EDGES))
DEPTHS = (1, 2, 3, 4)
SEEDS = (0, 1, 2)
METRICS = (
    "Deflection MAE (mm)",
    "Stress MAE (MPa)",
    "Deflection WAPE (%)",
    "Stress WAPE (%)",
)


def sample_band(
    bounds: tuple[float, float], rng: np.random.Generator, n: int = 500
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draw only the outstanding count so acceptance rates include all attempts."""
    batches = []
    remaining = n
    while remaining:
        batch = sample_candidates(rng, remaining, length_range=bounds)
        batches.append(batch)
        remaining -= valid_designs(batch).sum()
    draws = pd.concat(batches, ignore_index=True)
    return draws, draws[valid_designs(draws)].reset_index(drop=True)


def evaluation_sets(training: pd.DataFrame) -> dict[str, pd.DataFrame]:
    groups = {}
    diagnostics = []
    for bounds, stream in zip(
        BANDS, np.random.SeedSequence(18).spawn(len(BANDS)), strict=True
    ):
        draws, rows = sample_band(bounds, np.random.default_rng(stream))
        low, high = bounds
        label = f"{low:.2f}\u2013{high:.2f}"
        groups[label] = rows
        inside = coverage(training, rows, log=False).eq("inside hull")
        inside &= coverage(training, rows, log=True).eq("inside hull")
        diagnostics.append(
            {
                "Band (m)": label,
                "Drawn": len(draws),
                "Kept": len(rows),
                "Both hulls": inside.sum(),
                "Median h before (mm)": draws.height_m.median() * 1e3,
                "Median h after (mm)": rows.height_m.median() * 1e3,
                "Mean deflection (mm)": rows.tip_deflection_m.mean() * 1e3,
                "Mean stress (MPa)": rows.peak_stress_pa.mean() * 1e-6,
            }
        )
    print(
        pd.DataFrame(diagnostics).to_string(index=False, float_format="{:.4f}".format)
    )
    return groups


def score(actual: pd.DataFrame, predicted: pd.DataFrame) -> dict[str, float]:
    mae = regression_metrics(actual, predicted)["MAE (SI)"]
    # Ratio of sums avoids giving tiny deflections disproportionate influence.
    wape = 100 * mae / actual.abs().mean()
    return dict(
        zip(METRICS, [mae.iloc[0] * 1e3, mae.iloc[1] * 1e-6, *wape], strict=True)
    )


def evaluate(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    groups: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    import torch

    from beam_design.ml import neural_network as nn

    records = []

    def record(
        name: str, seed: int, predict: Callable[[pd.DataFrame], pd.DataFrame]
    ) -> None:
        for band, rows in groups.items():
            x, y = features_and_targets(rows)
            records.append(
                {"Band": band, "Model": name, "Seed": seed, **score(y, predict(x))}
            )

    if (training[FEATURE_COLUMNS + TARGET_COLUMNS] <= 0).any().any():
        raise ValueError("Log-linear fitting requires positive inputs and targets.")
    linear = regression.fit(training, log_linear=False)
    log_linear = regression.fit(training)
    record("Raw", 0, lambda x: regression.predict(x, linear))
    record("Log", 0, lambda x: regression.predict(x, log_linear))
    for depth in DEPTHS:
        for seed in SEEDS:
            torch.manual_seed(seed)
            net = nn.NeuralNetwork(
                len(FEATURE_COLUMNS), len(TARGET_COLUMNS), (32,) * depth
            )
            fitted = nn.fit(
                net,
                training,
                validation,
                epochs=200,
                batch_size=32,
                learning_rate=0.001,
            )
            record(f"NN{depth}", seed, lambda x, model=fitted: nn.predict(x, model))
    return pd.DataFrame(records).set_index(["Band", "Model", "Seed"])


def main() -> None:
    training, validation = (
        pd.read_csv(split_path(DEFAULT_PATH, split))
        for split in ("train", "validation")
    )
    groups = evaluation_sets(training)
    errors = evaluate(training, validation, groups)
    means = errors.groupby(level=["Band", "Model"]).mean()
    print(means.to_string(float_format="{:.5g}".format))
    print("Per-run results")
    print(errors.to_string(float_format="{:.5g}".format))
    plot_errors(means)


def plot_errors(means: pd.DataFrame) -> None:
    setup()
    fig, axes = plt.subplots(
        2, 2, figsize=(10.5, 6.4), sharex=True, layout="constrained"
    )
    fig.suptitle("Neural network error on independently sampled beams")
    centers = [(low + high) / 2 for low, high in BANDS]
    for ax, metric in zip(axes.T.flat, METRICS, strict=True):
        values = means[metric].unstack("Model")
        for depth, color, marker in zip(
            DEPTHS, COLORS, ("o", "D", "^", "s"), strict=True
        ):
            ax.scatter(
                centers,
                values[f"NN{depth}"],
                color=color,
                marker=marker,
                s=48,
                alpha=0.85,
                label=f"{depth} layer" + ("s" if depth > 1 else ""),
            )
        ax.axvline(
            1, color="0.4", linestyle="--", linewidth=1.2, label="Training length limit"
        )
        ax.set(
            ylabel=metric,
            xticks=centers,
            xticklabels=values.index,
            xlim=(0.75, 2),
            ylim=(0, None),
        )
        ax.tick_params(axis="x", labelsize=9)
    for ax in axes[1]:
        ax.set_xlabel("Length interval (m)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        fontsize=10,
    )
    save(fig, __file__, "length_errors")


if __name__ == "__main__":
    main()
