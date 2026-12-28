"""Linear and log-linear least squares for beam features and targets."""

from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd

from ..dataset import features_and_targets


@dataclass
class FittedRegression:
    weights: pd.DataFrame
    categorical_columns: tuple[str, ...]
    log_linear: bool


def _positive_log(values: pd.DataFrame) -> pd.DataFrame:
    valid = (np.isfinite(values) & (values > 0)).fillna(False).all()
    if not valid.all():
        invalid = ", ".join(valid.index[~valid])
        raise ValueError(f"Logarithms require finite positive values in {invalid}.")
    # NumPy ufuncs preserve pandas labels through DataFrame.__array_ufunc__.
    return cast(pd.DataFrame, np.log(values))


def design_matrix(
    features: pd.DataFrame,
    categorical_columns: list[str] | tuple[str, ...] | None = None,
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
    if feature_columns is None and "is_distributed" in training:
        raise ValueError(
            "Set feature_columns explicitly for load data to include or omit is_distributed."
        )
    features, targets = features_and_targets(
        training, feature_columns=feature_columns, target_columns=target_columns
    )

    missing = set(categorical_columns or []) - set(features.columns)
    if missing:
        raise ValueError(
            f"Include categorical columns in feature_columns: {sorted(missing)}"
        )

    if (
        log_linear
        and "is_distributed" in features
        and "is_distributed" not in (categorical_columns or ())
    ):
        raise ValueError(
            "Include is_distributed in categorical_columns for log-linear regression."
        )
    if "intercept" in features:
        raise ValueError("The feature name intercept is reserved.")
    for frame in (features, targets):
        if frame.empty or not frame.columns.is_unique:
            raise ValueError("Expected nonempty data with unique columns.")
        if not np.isfinite(frame.to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError(f"Expected finite values in {frame.columns.tolist()}.")

    if log_linear:
        matrix = design_matrix(features, categorical_columns)
        weights = _fit_coefficients(matrix, _positive_log(targets))
    else:
        means = features.mean()
        scales = features.std(ddof=0)
        if (features.nunique() < 2).any() or (scales == 0).any():
            raise ValueError(
                "Training data cannot uniquely determine all coefficients."
            )

        # Standardize only for the solve, since E and I have very different scales.
        matrix = ((features - means) / scales).assign(intercept=1.0)
        weights = _fit_coefficients(matrix, targets)
        slopes = weights.loc[features.columns].div(scales, axis="index")
        slopes.loc["intercept"] = weights.loc["intercept"] - means @ slopes
        weights = slopes

    return FittedRegression(weights, tuple(categorical_columns or ()), log_linear)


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
    expected = weights.index.drop("intercept")
    if not features.columns.is_unique or set(features.columns) != set(expected):
        raise ValueError(f"Expected fitted feature columns: {expected.tolist()}.")
    if not np.isfinite(features.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError(f"Expected finite values in {features.columns.tolist()}.")
    if fitted.log_linear:
        return cast(
            pd.DataFrame,
            np.exp(design_matrix(features, fitted.categorical_columns) @ weights),
        )
    else:
        return cast(pd.DataFrame, features.assign(intercept=1.0) @ weights)
