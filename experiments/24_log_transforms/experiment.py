"""Compare input and target transformations on the hollow beams from Experiment 23."""

from importlib import import_module
from typing import cast

import numpy as np
import pandas as pd
import torch

from beam_design.dataset import FEATURE_COLUMNS, TARGET_COLUMNS
from beam_design.dataset.sections import sample_hollow_rectangles, stratified_splits
from beam_design.ml import neural_network as nn
from beam_design.ml.evaluation import validate_predictions
from beam_design.ml.preprocessing import positive_log

plot_sweep = import_module("experiments.24_log_transforms.plot").plot_sweep

SEEDS = (0, 1, 2)
SCALES = pd.Series([1e3, 1e-6], index=TARGET_COLUMNS)

LOG_COLUMNS = {
    "A": [],
    "B": ["inertia_m4"],
    "C": FEATURE_COLUMNS,
    "D": [*FEATURE_COLUMNS, *TARGET_COLUMNS],
}


def transform(data: pd.DataFrame, log_columns: list[str]) -> pd.DataFrame:
    """Return a copy with natural logs applied only to the requested columns."""
    transformed = data.copy()
    if log_columns:
        transformed[log_columns] = positive_log(transformed[log_columns])
    return transformed


def fit_network(
    training: pd.DataFrame, validation: pd.DataFrame, seed: int, *, epochs: int = 200
) -> nn.FittedNeuralNetwork:
    """Match initialization, batch order and training settings from Experiment 23."""
    torch.manual_seed(seed)
    model = nn.NeuralNetwork(len(FEATURE_COLUMNS), len(TARGET_COLUMNS), (32, 32, 32))
    torch.manual_seed(seed + 1000)
    return nn.fit(
        model,
        training,
        validation,
        epochs=epochs,
        batch_size=128,
        learning_rate=0.001,
        feature_columns=FEATURE_COLUMNS,
    )


def predict_si(
    features: pd.DataFrame, fitted: nn.FittedNeuralNetwork, model: str
) -> pd.DataFrame:
    """Undo target logging after the network reverses standardization."""
    predicted = nn.predict(features, fitted)
    return cast(pd.DataFrame, np.exp(predicted)) if model == "D" else predicted


def validation_errors(
    actual: pd.DataFrame, predicted: pd.DataFrame
) -> dict[str, float]:
    """Compute errors in mm and MPa after reversing target transformations."""
    validate_predictions(actual, predicted)
    errors = (predicted - actual) * SCALES
    mae = errors.abs().mean()
    mse = errors.pow(2).mean()
    return {
        "MAE (mm)": mae["tip_deflection_m"],
        "MAE (MPa)": mae["peak_stress_pa"],
        "MSE (mm²)": mse["tip_deflection_m"],
        "MSE (MPa²)": mse["peak_stress_pa"],
    }


def main() -> None:
    torch.set_num_threads(1)
    training, validation, _ = stratified_splits(sample_hollow_rectangles())
    actual = validation[TARGET_COLUMNS]
    # Use the same beam and thickness range as the Experiment 23 diagnostic.
    sweep = import_module("experiments.23_wall_thickness.experiment").validation_sweep(
        validation
    )
    curves = {}
    scores = []
    for model, columns in LOG_COLUMNS.items():
        train = transform(training, columns)
        valid = transform(validation, columns)
        sweep_features = transform(sweep, columns)[FEATURE_COLUMNS]
        for seed in SEEDS:
            fitted = fit_network(train, valid, seed)
            predicted = predict_si(valid[FEATURE_COLUMNS], fitted, model)
            curves[model, seed] = predict_si(sweep_features, fitted, model) * SCALES
            scores.append(
                {"Model": model, "Seed": seed, **validation_errors(actual, predicted)}
            )
    results = pd.DataFrame(scores)
    print(results.to_string(index=False))
    print(results.drop(columns="Seed").groupby("Model").mean().to_string())

    responses = pd.concat(curves, axis=1)
    analytical = sweep[TARGET_COLUMNS] * SCALES
    analytical.index = responses.index = sweep.wall_thickness_m * 1000
    plot_sweep(analytical, responses)


if __name__ == "__main__":
    main()
