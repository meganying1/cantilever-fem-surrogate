"""Can a surrogate trained on tapered FEM beams predict sag at new lengths?"""

from collections.abc import Iterable
from importlib import import_module
from typing import cast

import numpy as np
import pandas as pd
import torch

from beam_design import analytical, fem
from beam_design.geometry import Beam, Rectangle, TaperedBeam
from beam_design.loads import Load, TipLoad
from beam_design.material import Material
from beam_design.ml import neural_network as nn
from beam_design.ml import regression
from beam_design.ml.evaluation import validate_predictions
from beam_design.ml.preprocessing import positive_log

plot_diagnostics = import_module("experiments.26_fem_surrogate.plot").plot_diagnostics

ROOT = Rectangle(0.020, 0.020)
MATERIAL = Material(70e9)
LOAD = TipLoad(10.0)
ELEMENTS = 32
FEATURES = ["length_m", "height_ratio"]
TARGET = "tip_deflection_m"


def make_beam(length: float, ratio: float) -> Beam | TaperedBeam:
    if ratio == 1:
        return Beam(length, ROOT)
    return TaperedBeam(length, ROOT, Rectangle(ROOT.width, ROOT.height * ratio))


def fem_tip(
    beam: Beam | TaperedBeam, elements: int = ELEMENTS, load: Load = LOAD
) -> float:
    return fem.tip_deflection(beam, MATERIAL, load, elements)


def check_mesh(ratios: Iterable[float] | None = None) -> float:
    """Check the taper range at the longest length against integration."""
    if ratios is None:
        ratios = np.linspace(0.25, 1, 20)
    worst = 0.0
    for ratio in ratios:
        beam = make_beam(0.79, float(ratio))
        reference = analytical.tip_deflection(beam, MATERIAL, LOAD)
        for elements in (ELEMENTS, 2 * ELEMENTS):
            error = abs(fem_tip(beam, elements) / reference - 1)
            if not error < 1e-5:
                raise ValueError(
                    f"Mesh check failed at {ratio=}, {elements=}, {error=}"
                )
            worst = max(worst, error)
    return worst


def designs() -> pd.DataFrame:
    """Hold out whole lengths, retaining all four familiar-domain corners."""
    rows = []
    for cm in range(30, 80):
        if cm >= 70:
            split = "longer"
        elif cm % 10 == 5:
            split = "familiar"
        elif cm % 10 in (2, 7):
            split = "validation"
        else:
            split = "training"
        rows.extend((cm / 100, ratio, split) for ratio in np.linspace(0.25, 1, 20))
    return pd.DataFrame(rows, columns=[*FEATURES, "split"])


def dataset() -> pd.DataFrame:
    data = designs()
    data[TARGET] = [
        fem_tip(make_beam(length, ratio))
        for length, ratio in data[FEATURES].itertuples(index=False, name=None)
    ]
    return data


def predict_grid(
    data: pd.DataFrame, *, epochs: int = 200, seeds: tuple[int, ...] = (0, 1, 2)
) -> dict[str, pd.DataFrame]:
    columns = [*FEATURES, TARGET]
    train = data.loc[data.split == "training", columns]
    valid = data.loc[data.split == "validation", columns]
    baseline = regression.fit(train, feature_columns=FEATURES, target_columns=[TARGET])
    predictions = {"log-linear": regression.predict(data[FEATURES], baseline)}
    for seed in seeds:
        torch.manual_seed(seed)
        fitted = nn.fit(
            nn.NeuralNetwork(2, 1, (32, 32, 32)),
            positive_log(train),
            positive_log(valid),
            epochs=epochs,
            batch_size=128,
            learning_rate=0.001,
            feature_columns=FEATURES,
            target_columns=[TARGET],
        )
        logged = nn.predict(positive_log(data[FEATURES]), fitted)
        predictions[f"network {seed}"] = cast(pd.DataFrame, np.exp(logged))

    return predictions


def summarize(data: pd.DataFrame, predictions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    test = data.loc[data.split.isin(["familiar", "longer"])]
    rows = []
    for name, prediction in predictions.items():
        prediction = prediction.loc[test.index]
        validate_predictions(test[[TARGET]], prediction)
        error = (prediction[TARGET] - test[TARGET]).abs()
        for split, group in test.groupby("split"):
            absolute = error.loc[group.index]
            rows.append(
                (
                    split,
                    name,
                    len(group),
                    absolute.mean() * 1000,
                    absolute.max() * 1000,
                    (absolute / group[TARGET]).mean() * 100,
                )
            )
    return pd.DataFrame(
        rows, columns=["range", "model", "n", "MAE_mm", "max_mm", "MAPE_pct"]
    )


def evaluate(
    data: pd.DataFrame, *, epochs: int = 200, seeds: tuple[int, ...] = (0, 1, 2)
) -> pd.DataFrame:
    return summarize(data, predict_grid(data, epochs=epochs, seeds=seeds))


def main() -> None:
    torch.set_num_threads(1)
    print(f"Maximum relative mesh check error: {check_mesh():.3g}")
    data = dataset()
    predictions = predict_grid(data)
    print(summarize(data, predictions).to_string(index=False))
    plot_diagnostics(
        data,
        pd.DataFrame({name: values[TARGET] for name, values in predictions.items()}),
        TARGET,
    )


if __name__ == "__main__":
    main()
