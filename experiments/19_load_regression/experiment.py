"""Can regression distinguish equal total forces applied at the tip and over the span?"""

import numpy as np
import pandas as pd

from beam_design.dataset import (
    FEATURE_COLUMNS,
    LOADS_PATH,
    TARGET_COLUMNS,
    split_path,
)
from beam_design.ml.evaluation import regression_metrics
from beam_design.ml.regression import FittedRegression, fit, predict
from beam_design.ml.sections import coverage

FLAG = "is_distributed"
UNITS = pd.Series({"tip_deflection_m": 1e3, "peak_stress_pa": 1e-6})


def paired_indices(data: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Match the two loads by physical inputs, independent of CSV row order."""
    if not data[FLAG].isin([0, 1]).all() or not data.index.is_unique:
        raise ValueError("Expected binary load indicators and unique row indices.")
    keys = pd.MultiIndex.from_frame(data[FEATURE_COLUMNS])
    rows = pd.Series(data.index, index=keys)
    tip = rows[data[FLAG].eq(0).to_numpy()].sort_index()
    uniform = rows[data[FLAG].eq(1).to_numpy()].sort_index()
    if tip.empty or not tip.index.is_unique or not tip.index.equals(uniform.index):
        raise ValueError("Each beam must have exactly one tip and one uniform load.")
    return tip, uniform


def load_gap(values: pd.DataFrame, tip: pd.Series, uniform: pd.Series) -> np.ndarray:
    """Subtract uniform from tip responses after matching the beam designs."""
    return values.loc[tip.values].to_numpy() - values.loc[uniform.values].to_numpy()


def fit_models(
    training: pd.DataFrame,
) -> dict[tuple[str, bool], FittedRegression]:
    """Fit each model with and without the load indicator."""
    models = {}
    for model, log_linear in (("Raw", False), ("Log", True)):
        for flag in (False, True):
            indicators = [FLAG] if flag else []
            columns = FEATURE_COLUMNS + indicators
            models[model, flag] = fit(
                training,
                feature_columns=columns,
                categorical_columns=indicators,
                log_linear=log_linear,
            )
    return models


def model_predictions(data: pd.DataFrame, fitted: FittedRegression) -> pd.DataFrame:
    columns = [*FEATURE_COLUMNS, *fitted.categorical_columns]
    return predict(data[columns], fitted)


def validate_paired_splits(
    training: pd.DataFrame, validation: pd.DataFrame
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Verify paired loads in both splits and reject shared beam designs."""
    train_tip, _ = paired_indices(training)
    tip, uniform = paired_indices(validation)
    if not train_tip.index.intersection(tip.index).empty:
        raise ValueError("Training and validation share beam designs.")
    return train_tip, tip, uniform


def evaluate(
    training: pd.DataFrame, validation: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, bool], pd.DataFrame]]:
    """Score both regression families with and without the load indicator."""
    _, tip, uniform = validate_paired_splits(training, validation)

    actual = validation[TARGET_COLUMNS]
    actual_gap = load_gap(actual, tip, uniform)
    if not (actual_gap > 0).all():
        raise ValueError("Expected larger tip-load magnitudes for both targets.")
    groups = {"All": validation.index, "Tip": tip.values, "Uniform": uniform.values}
    scores = []
    comparisons = []
    coefficients = {}
    for (model, flag), fitted in fit_models(training).items():
        predicted = model_predictions(validation, fitted)
        coefficients[model, flag] = fitted.weights
        for group, rows in groups.items():
            metrics = regression_metrics(actual.loc[rows], predicted.loc[rows])
            mae = metrics["MAE (SI)"] * UNITS
            scores.append(
                (model, flag, group, mae.tip_deflection_m, mae.peak_stress_pa)
            )

        # The same prediction for both loads is a tie, not a correct ranking.
        gap = load_gap(predicted, tip, uniform)
        gap_mae = np.abs(gap - actual_gap).mean(axis=0)
        for i, target in enumerate(TARGET_COLUMNS):
            comparisons.append(
                (
                    model,
                    flag,
                    target,
                    gap_mae[i] * UNITS[target],
                    100 * (predicted[target] < 0).mean(),
                    100 * (gap[:, i] > 0).mean(),
                    100 * (gap[:, i] == 0).mean(),
                )
            )

    errors = pd.DataFrame(
        scores,
        columns=["Model", "Flag", "Load", "Deflection MAE (mm)", "Stress MAE (MPa)"],
    )
    checks = pd.DataFrame(
        comparisons,
        columns=[
            "Model",
            "Flag",
            "Target",
            "Gap MAE (mm or MPa)",
            "Negative (%)",
            "Tip > uniform (%)",
            "Tied (%)",
        ],
    )
    return errors, checks, coefficients


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = [split_path(LOADS_PATH, split) for split in ("train", "validation")]
    if not all(path.exists() for path in paths):
        raise FileNotFoundError(
            "Generate paired CSVs with python -m beam_design.dataset --loads"
        )
    return pd.read_csv(paths[0]), pd.read_csv(paths[1])


def main() -> None:
    training, validation = load_splits()
    errors, checks, weights = evaluate(training, validation)
    train = training[training[FLAG] == 0]
    valid = validation[validation[FLAG] == 0]
    inside = coverage(train, valid, log=False).eq("inside hull")
    inside &= coverage(train, valid, log=True).eq("inside hull")
    print(
        f"{len(train)} training and {len(valid)} validation beams, two loads per beam."
    )
    print(f"{inside.sum()} validation beams inside both training hulls.")
    print(errors.to_string(index=False, float_format="{:.6g}".format))
    print(checks.to_string(index=False))
    print("Coefficients fitted in SI units (natural logs for log-linear regression)")
    for (model, flag), coefficients in weights.items():
        print(f"{model}, flag={flag}")
        print(coefficients.to_string(float_format="{:.7g}".format))
    print("Uniform / tip multipliers from the log-linear indicator")
    print(np.exp(weights["Log", True].loc[FLAG]).to_string())


if __name__ == "__main__":
    main()
