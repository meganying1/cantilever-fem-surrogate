"""Separate missing wall thickness from limitations of a log-linear model."""

from dataclasses import asdict
from importlib import import_module

import numpy as np
import pandas as pd
import torch

from beam_design.dataset import FEATURE_COLUMNS, TARGET_COLUMNS
from beam_design.dataset.common import calculate_derived_values
from beam_design.dataset.sections import sample_hollow_rectangles, stratified_splits
from beam_design.geometry import Beam, HollowRectangle
from beam_design.loads import TipLoad
from beam_design.material import Material
from beam_design.ml import neural_network as nn
from beam_design.ml import regression
from beam_design.ml.evaluation import regression_metrics

_plot = import_module("experiments.23_wall_thickness.plot")
plot_errors = _plot.plot_errors
plot_sweep = _plot.plot_sweep

BASE = ["length_m", "width_m", "height_m", "force_n", "youngs_modulus_pa"]
THICKNESS = "wall_thickness_m"
FEATURES = {
    "AD": BASE,
    "BE": [*BASE, THICKNESS],
    "CF": FEATURE_COLUMNS,
}
SEEDS = (0, 1, 2)
SCALES = pd.Series([1e3, 1e-6], index=TARGET_COLUMNS)


def validation_sweep(validation: pd.DataFrame) -> pd.DataFrame:
    """Vary only thickness for the design nearest median mean tip deflection."""
    means = validation.groupby(BASE).tip_deflection_m.mean()
    key = (means - means.median()).abs().idxmin()
    group = validation.groupby(BASE).get_group(key)
    length, width, height, force, modulus = key
    load, material = TipLoad(force), Material(modulus)
    walls = group[THICKNESS]
    base = dict(zip(BASE, key, strict=True))
    rows = []
    for t in np.linspace(walls.min(), walls.max(), 101):
        beam = Beam(length, HollowRectangle(width, height, float(t)))
        values = calculate_derived_values(beam, load, material)
        rows.append({**base, THICKNESS: t, **asdict(values)})
    return pd.DataFrame(rows)


def irreducible_mse(validation: pd.DataFrame) -> pd.Series:
    """Minimum validation MSE in mm² and MPa² for predictors using only BASE."""
    actual = validation[TARGET_COLUMNS]
    means = validation.groupby(BASE)[TARGET_COLUMNS].transform("mean")
    return ((actual - means) * SCALES).pow(2).mean()


def fit_network(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    seed: int,
    *,
    feature_columns: list[str] = FEATURE_COLUMNS,
    epochs: int = 200,
) -> nn.FittedNeuralNetwork:
    """Match initialization, batch order and training settings across experiments 23-25."""
    torch.manual_seed(seed)
    model = nn.NeuralNetwork(len(feature_columns), len(TARGET_COLUMNS), (32, 32, 32))
    # Match batch order even when the input layers consume different RNG draws.
    torch.manual_seed(seed + 1000)
    return nn.fit(
        model,
        training,
        validation,
        epochs=epochs,
        batch_size=128,
        learning_rate=0.001,
        feature_columns=feature_columns,
    )


def evaluate(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    seeds: tuple[int, ...] = SEEDS,
    epochs: int = 200,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return validation scores per fit and sweep predictions in mm and MPa."""
    if not training[BASE].merge(validation[BASE], on=BASE).empty:
        raise ValueError("Training and validation share a base design.")
    sweep = validation_sweep(validation)
    actual = validation[TARGET_COLUMNS]
    scores = []
    curves = {"Analytical": sweep[TARGET_COLUMNS] * SCALES}

    def record(model: str, seed: int | None, predicted: pd.DataFrame) -> None:
        mae = regression_metrics(actual, predicted)["MAE (SI)"] * SCALES
        mse = ((predicted - actual) * SCALES).pow(2).mean()
        scores.append((model, seed, *mae, *mse))

    for (linear, network), columns in FEATURES.items():
        fitted = regression.fit(training, feature_columns=columns)
        record(linear, None, regression.predict(validation[columns], fitted))
        curves[linear] = regression.predict(sweep[columns], fitted) * SCALES
        runs = []
        for seed in seeds:
            trained = fit_network(
                training, validation, seed, feature_columns=columns, epochs=epochs
            )
            record(network, seed, nn.predict(validation[columns], trained))
            prediction = nn.predict(sweep[columns], trained) * SCALES
            curves[f"{network}:{seed}"] = prediction
            runs.append(prediction)
        curves[network] = pd.concat(runs).groupby(level=0).mean()

    results = pd.DataFrame(
        scores,
        columns=["Model", "Seed", "MAE (mm)", "MAE (MPa)", "MSE (mm²)", "MSE (MPa²)"],
    )
    lines = pd.concat(curves, axis=1)
    lines.index = (sweep[THICKNESS] * 1000).rename("wall_thickness_mm")
    return results, lines


def main() -> None:
    torch.set_num_threads(1)
    training, validation, _ = stratified_splits(sample_hollow_rectangles())
    sweep = validation_sweep(validation)
    print("Sweep endpoints (SI)")
    print(sweep.iloc[[0, -1]].to_string(index=False))
    groups = validation.groupby(BASE)
    for column in (THICKNESS, "inertia_m4"):
        change = sweep[column].iloc[-1] - sweep[column].iloc[0]
        scale = training[column].std(ddof=0)
        spans = (groups[column].max() - groups[column].min()) / scale
        print(column, "sweep change in training SDs:", change / scale)
        print(
            "Median validation span:",
            spans.median(),
            "designs below 0.1 SD:",
            (spans < 0.1).sum(),
        )
    response = groups.tip_deflection_m
    print(
        "Median fractional deflection drop:",
        (1 - response.min() / response.max()).median(),
    )
    results, curves = evaluate(training, validation)
    print(results.to_string(index=False))
    averages = results.drop(columns="Seed").groupby("Model").mean()
    print(averages.to_string())
    comparison = averages.loc[["A", "D"], ["MSE (mm²)", "MSE (MPa²)"]].copy()
    comparison.loc["Minimum without thickness"] = irreducible_mse(validation).to_numpy()
    print(comparison.to_string())
    plot_errors(results)
    plot_sweep(curves)


if __name__ == "__main__":
    main()
