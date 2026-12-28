"""Compare input and target transformations on the hollow beams from Experiment 23."""

from typing import cast

import numpy as np
import pandas as pd
import torch

from beam_design.dataset import FEATURE_COLUMNS, TARGET_COLUMNS
from beam_design.dataset.sections import sample_hollow_rectangles, stratified_splits
from beam_design.ml import neural_network as nn
from beam_design.ml.evaluation import regression_metrics
from beam_design.ml.preprocessing import positive_log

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


def main() -> None:
    torch.set_num_threads(1)
    training, validation, _ = stratified_splits(sample_hollow_rectangles())
    actual = validation[TARGET_COLUMNS]
    scores = []
    for model, columns in LOG_COLUMNS.items():
        train = transform(training, columns)
        valid = transform(validation, columns)
        for seed in SEEDS:
            fitted = fit_network(train, valid, seed)
            predicted = nn.predict(valid[FEATURE_COLUMNS], fitted)
            if model == "D":
                predicted = cast(pd.DataFrame, np.exp(predicted))
            mae = regression_metrics(actual, predicted)["MAE (SI)"] * SCALES
            scores.append((model, seed, *mae))
    results = pd.DataFrame(scores, columns=["Model", "Seed", "MAE (mm)", "MAE (MPa)"])
    print(results.to_string(index=False))
    print(results.groupby("Model")[["MAE (mm)", "MAE (MPa)"]].mean())


if __name__ == "__main__":
    main()
