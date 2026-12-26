"""Does sharing a network across two load types increase validation MAE?"""

from importlib import import_module
from math import ceil

import pandas as pd
import torch

from beam_design.dataset import FEATURE_COLUMNS, TARGET_COLUMNS
from beam_design.ml import neural_network as nn
from beam_design.ml.evaluation import regression_metrics

loads = import_module("experiments.19_load_regression.experiment")
BATCH_SIZE = 32
DEPTHS = (1, 2, 3, 4)
SEEDS = tuple(range(10))
LOADS = ("Tip", "Uniform")
METRICS = ["Deflection (mm)", "Stress (MPa)"]


def score_run(training, validation, depth, seed, *, epochs):
    """Compare each specialist with the shared network at two training budgets."""
    records = []

    def record_errors(valid, fitted, name):
        predictions = nn.predict(valid[fitted.feature_means.index], fitted)
        for load, rows in valid.groupby(loads.FLAG):
            metrics = regression_metrics(
                rows[TARGET_COLUMNS], predictions.loc[rows.index]
            )
            mae = metrics["MAE (SI)"] * loads.UNITS
            records.append(
                (
                    depth,
                    seed,
                    LOADS[load],
                    name,
                    mae.tip_deflection_m,
                    mae.peak_stress_pa,
                )
            )

    def on_epoch_end(epoch: int, fitted: nn.FittedNeuralNetwork) -> None:
        if epoch == epochs // 2:
            record_errors(validation, fitted, "Shared, equal updates")

    for flag in (0, 1, None):
        if flag is None:
            train, valid = training, validation
            columns = [*FEATURE_COLUMNS, loads.FLAG]
        else:
            train = training[training[loads.FLAG] == flag]
            valid = validation[validation[loads.FLAG] == flag]
            columns = FEATURE_COLUMNS

        torch.manual_seed(seed)
        model = nn.NeuralNetwork(len(columns), len(TARGET_COLUMNS), (32,) * depth)
        fitted = nn.fit(
            model,
            train,
            valid,
            epochs=epochs,
            batch_size=BATCH_SIZE,
            learning_rate=0.001,
            feature_columns=columns,
            on_epoch_end=on_epoch_end if flag is None else None,
        )
        name = "Shared, equal epochs" if flag is None else "Separate"
        record_errors(valid, fitted, name)
    return records


def evaluate(training, validation, *, depths=DEPTHS, seeds=SEEDS, epochs=200):
    train_tip, _ = loads.paired_indices(training)
    valid_tip, _ = loads.paired_indices(validation)
    if not train_tip.index.intersection(valid_tip.index).empty:
        raise ValueError("Training and validation share beam designs.")
    separate_steps = epochs * ceil(len(train_tip) / BATCH_SIZE)
    shared_steps = (epochs // 2) * ceil(len(training) / BATCH_SIZE)
    if epochs < 2 or separate_steps != shared_steps:
        raise ValueError(
            "Halving shared epochs must match the specialist update count."
        )
    records = []
    for depth in depths:
        for seed in seeds:
            records.extend(score_run(training, validation, depth, seed, epochs=epochs))
    return pd.DataFrame(records, columns=["Depth", "Seed", "Load", "Model", *METRICS])


def report(errors):
    """Compare each shared fit against the same seed, depth and load."""

    print("Validation MAE by run")
    print(errors.to_string(index=False, float_format="{:.5f}".format))
    print("Mean validation MAE across seeds")
    print(
        errors.groupby(["Depth", "Load", "Model"], sort=False)[METRICS]
        .mean()
        .to_string(float_format="{:.5f}".format)
    )

    paired = errors.set_index(["Depth", "Load", "Seed", "Model"])[METRICS]
    baseline = paired.xs("Separate", level="Model")
    for name in ("Shared, equal updates", "Shared, equal epochs"):
        delta = paired.xs(name, level="Model") - baseline
        print(f"{name} minus separate MAE, mean across seeds")
        grouped = delta.groupby(level=["Depth", "Load"])
        print(grouped.mean().to_string(float_format="{:+.5f}".format))
        print("Seeds with higher shared MAE")
        print(delta.gt(0).groupby(level=["Depth", "Load"]).sum().to_string())


def main():
    torch.set_num_threads(1)
    report(evaluate(*loads.load_splits()))


if __name__ == "__main__":
    main()
