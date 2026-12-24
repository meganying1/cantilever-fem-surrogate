"""Can log-linear regression recover the cantilever equations from data?"""

import pandas as pd
from tabulate import tabulate

from beam_design.dataset import DEFAULT_PATH, features_and_targets
from beam_design.ml.evaluation import regression_metrics
from beam_design.ml.regression import fit, predict


def main() -> None:
    training = pd.read_csv(DEFAULT_PATH.with_stem(f"{DEFAULT_PATH.stem}_train"))
    validation = pd.read_csv(DEFAULT_PATH.with_stem(f"{DEFAULT_PATH.stem}_validation"))
    fitted = fit(training)
    print(f"Log-linear coefficients fitted to {len(training)} beams")
    print(
        tabulate(
            fitted.weights, headers="keys", floatfmt=".6f", tablefmt="rounded_outline"
        )
    )

    features, actual = features_and_targets(validation)
    predicted = predict(features, fitted)
    metrics = regression_metrics(actual, predicted)
    print(f"Validation errors on {len(validation)} beams")
    print(tabulate(metrics, headers="keys", floatfmt=".3e", tablefmt="rounded_outline"))


if __name__ == "__main__":
    main()
