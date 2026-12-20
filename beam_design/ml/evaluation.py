"""Regression errors in physical units, reported separately for each target."""

import pandas as pd


def regression_metrics(actual: pd.DataFrame, predicted: pd.DataFrame) -> pd.DataFrame:
    """Compare aligned predictions and observations with nonzero reference values."""
    if not actual.index.equals(predicted.index) or not actual.columns.equals(
        predicted.columns
    ):
        raise ValueError("Actual and predicted rows and columns must match.")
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
