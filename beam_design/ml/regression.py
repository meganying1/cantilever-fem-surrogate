"""Linear and log-linear least squares for beam features and targets."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..dataset import features_and_targets


@dataclass
class FittedRegression:
    weights: pd.DataFrame
    categorical_columns: list[str] | None
    log_linear: bool


def _positive_log(values: pd.DataFrame) -> pd.DataFrame:
    valid = (np.isfinite(values) & (values > 0)).fillna(False).all()
    if not valid.all():
        invalid = ", ".join(valid.index[~valid])
        raise ValueError(f"Logarithms require finite positive values in {invalid}.")
    return np.log(values)


def design_matrix(
    features: pd.DataFrame,
    categorical_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Log-transform continuous features, preserve categorical indicators, and add an intercept."""
    continuous_columns = (
        features.columns[~features.columns.isin(categorical_columns)]
        if categorical_columns
        else features.columns
    )
    matrix = features.copy()
    matrix[continuous_columns] = _positive_log(matrix[continuous_columns])
    return matrix.assign(intercept=1.0)


def fit(
    training: pd.DataFrame,
    *,
    feature_columns: list[str] | None = None,
    categorical_columns: list[str] | None = None,
    target_columns: list[str] | None = None,
    log_linear: bool = True,
) -> FittedRegression:
    """Fit one column of coefficients per target using least squares."""
    features, targets = features_and_targets(
        training, feature_columns=feature_columns, target_columns=target_columns
    )

    missing = set(categorical_columns or []) - set(features.columns)
    if missing:
        raise ValueError(
            f"Include categorical columns in feature_columns: {sorted(missing)}"
        )

    if log_linear:
        matrix = design_matrix(features, categorical_columns)
        weights = _fit_coefficients(matrix, _positive_log(targets))
    else:
        means = features.mean()
        scales = features.std(ddof=0)
        if (scales == 0).any():
            raise ValueError(
                "Training data cannot uniquely determine all coefficients."
            )

        # Standardize only for the solve, since E and I have very different scales.
        matrix = ((features - means) / scales).assign(intercept=1.0)
        weights = _fit_coefficients(matrix, targets)
        slopes = weights.loc[features.columns].div(scales, axis="index")
        slopes.loc["intercept"] = weights.loc["intercept"] - means @ slopes
        weights = slopes

    return FittedRegression(weights, categorical_columns, log_linear)


def _fit_coefficients(matrix: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    weights, _, rank, _ = np.linalg.lstsq(matrix, targets, rcond=None)
    if rank < matrix.shape[1]:
        raise ValueError("Training data cannot uniquely determine all coefficients.")
    return pd.DataFrame(weights, index=matrix.columns, columns=targets.columns)


def predict(
    features: pd.DataFrame,
    fitted: FittedRegression,
) -> pd.DataFrame:
    """Predict target values in physical units using the fitted regression model."""
    weights = fitted.weights
    if fitted.log_linear:
        return np.exp(design_matrix(features, fitted.categorical_columns) @ weights)
    else:
        return features.assign(intercept=1.0) @ weights
