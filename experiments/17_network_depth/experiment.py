"""Test whether adding hidden layers improves validation and longer-beam MAE."""

from importlib import import_module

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

# Numbered experiment folders require a dynamic import. Reuse the exact paired
# comparison from Experiment 16, which already reports the one-layer baseline.
baseline = import_module("experiments.16_small_neural_network.experiment")
DEPTHS = (2, 3, 4)
WIDTH = 32
SEEDS = (0, 1, 2)


def main():
    training, validation = (
        pd.read_csv(DEFAULT_PATH.with_stem(f"{DEFAULT_PATH.stem}_{split}"))
        for split in ("train", "validation")
    )
    original, longer = baseline.paired_beams(training, validation)
    groups = {"Validation": validation, "Matched": original, "Longer": longer}
    records = []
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


if __name__ == "__main__":
    main()
