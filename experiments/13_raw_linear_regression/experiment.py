"""Compare raw and log-linear regression on the same cantilevers."""

import pandas as pd
from tabulate import tabulate

from beam_design.dataset import DEFAULT_PATH, features_and_targets
from beam_design.ml.evaluation import regression_metrics
from beam_design.ml.regression import fit, fit_linear, predict, predict_linear


def main() -> None:
    training = pd.read_csv(DEFAULT_PATH.with_stem(f"{DEFAULT_PATH.stem}_train"))
    validation = pd.read_csv(DEFAULT_PATH.with_stem(f"{DEFAULT_PATH.stem}_validation"))
    features, actual = features_and_targets(validation)
    predictions = {
        "Raw linear": predict_linear(features, fit_linear(training)),
        "Log-linear": predict(features, fit(training)),
    }
    print(f"Models fitted on {len(training)} beams and evaluated on {len(validation)}")
    for name, predicted in predictions.items():
        print(name)
        metrics = regression_metrics(actual, predicted)
        print(
            tabulate(
                metrics, headers="keys", floatfmt=".3e", tablefmt="rounded_outline"
            )
        )


if __name__ == "__main__":
    main()
