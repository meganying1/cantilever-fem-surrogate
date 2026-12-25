"""Regression errors in physical units, reported separately for each target."""

import numpy as np
import pandas as pd


def validate_predictions(actual: pd.DataFrame, predicted: pd.DataFrame) -> None:
    """Check both frames before pandas can silently omit missing observations."""
    if actual.empty or predicted.empty:
        raise ValueError("Evaluation requires observations and targets.")
    if not actual.index.equals(predicted.index) or not actual.columns.equals(
        predicted.columns
    ):
        raise ValueError("Actual and predicted rows and columns must match.")
    for name, frame in (("Actual", actual), ("Predicted", predicted)):
        if not np.isfinite(frame.to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError(f"{name} values must be finite.")


def regression_metrics(actual: pd.DataFrame, predicted: pd.DataFrame) -> pd.DataFrame:
    """Compare aligned predictions and observations with nonzero reference values."""
    validate_predictions(actual, predicted)
    if (actual == 0).any().any():
        raise ValueError("Relative error requires nonzero reference values.")
    error = (predicted - actual).abs()
    return pd.DataFrame(
        {
            "MAE (SI)": error.mean(),
            "Max absolute error (SI)": error.max(),
            "Max relative error": (error / actual.abs()).max(),
        }
    )
