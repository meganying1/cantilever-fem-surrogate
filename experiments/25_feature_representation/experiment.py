"""Does logging inputs and targets change which section features work best?"""

from typing import cast

import numpy as np
import pandas as pd
import torch

from beam_design.dataset import FEATURE_COLUMNS, TARGET_COLUMNS
from beam_design.dataset.sections import sample_hollow_rectangles, stratified_splits
from beam_design.ml import neural_network as nn
from beam_design.ml.evaluation import validate_predictions
from beam_design.ml.preprocessing import positive_log

BASE = ["length_m", "width_m", "height_m", "force_n", "youngs_modulus_pa"]
DIMENSIONS = [*BASE, "wall_thickness_m"]
MODELS = {
    "A": (DIMENSIONS, False),
    "B": (FEATURE_COLUMNS, False),
    "C": (DIMENSIONS, True),
    "D": (FEATURE_COLUMNS, True),
}
SCALES = pd.Series([1e3, 1e-6], index=TARGET_COLUMNS)


def evaluate(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 200,
) -> pd.DataFrame:
    """Return one row of physical-unit validation errors per network and seed."""
    if not training[BASE].merge(validation[BASE], on=BASE).empty:
        raise ValueError("Training and validation share a base design.")
    actual = validation[TARGET_COLUMNS]
    scores = []
    for name, (features, logged) in MODELS.items():
        columns = [*features, *TARGET_COLUMNS]
        train, valid = training[columns], validation[columns]
        if logged:
            train, valid = positive_log(train), positive_log(valid)
        for seed in seeds:
            torch.manual_seed(seed)
            model = nn.NeuralNetwork(len(features), len(TARGET_COLUMNS), (32, 32, 32))
            # Match batch order despite different input layer sizes.
            torch.manual_seed(seed + 1000)
            fitted = nn.fit(
                model,
                train,
                valid,
                epochs=epochs,
                batch_size=128,
                learning_rate=0.001,
                feature_columns=features,
            )
            predicted = nn.predict(valid[features], fitted)
            if logged:
                predicted = cast(pd.DataFrame, np.exp(predicted))
            validate_predictions(actual, predicted)
            errors = (predicted - actual) * SCALES
            scores.append((name, seed, *errors.abs().mean(), *errors.pow(2).mean()))
    return pd.DataFrame(
        scores,
        columns=["Model", "Seed", "MAE (mm)", "MAE (MPa)", "MSE (mm²)", "MSE (MPa²)"],
    )


def main() -> None:
    torch.set_num_threads(1)
    training, validation, _ = stratified_splits(sample_hollow_rectangles())
    results = evaluate(training, validation)
    print(results.to_string(index=False))
    print(results.drop(columns="Seed").groupby("Model").mean().to_string())


if __name__ == "__main__":
    main()
