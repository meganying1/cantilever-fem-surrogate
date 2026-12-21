"""Linear and log-linear least squares for beam features and targets."""

import numpy as np
import pandas as pd

from ..dataset import features_and_targets


def design_matrix(features: pd.DataFrame) -> pd.DataFrame:
    """Each row contains five log features and a constant for the intercept."""
    return np.log(features).assign(intercept=1.0)


def fit(training: pd.DataFrame) -> pd.DataFrame:
    """Fit one column of coefficients per target using least squares."""
    features, targets = features_and_targets(training)
    matrix = design_matrix(features)
    # Solve matrix @ weights ≈ log(targets) for both outputs at once.
    return _fit_coefficients(matrix, np.log(targets))


def _fit_coefficients(matrix: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    weights, _, rank, _ = np.linalg.lstsq(matrix, targets, rcond=None)
    if rank < matrix.shape[1]:
        raise ValueError("Training data cannot uniquely determine all coefficients.")
    return pd.DataFrame(weights, index=matrix.columns, columns=targets.columns)


def predict(features: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    """Convert predicted log values back to meters and pascals."""
    return np.exp(design_matrix(features) @ weights)


def fit_linear(training: pd.DataFrame) -> pd.DataFrame:
    """Fit an affine model in physical units without log transforms."""
    features, targets = features_and_targets(training)
    means = features.mean()
    scales = features.std(ddof=0)
    if (scales == 0).any():
        raise ValueError("Training data cannot uniquely determine all coefficients.")

    # Standardize only for the solve, since E and I have very different scales.
    matrix = ((features - means) / scales).assign(intercept=1.0)
    weights = _fit_coefficients(matrix, targets)
    slopes = weights.loc[features.columns].div(scales, axis="index")
    slopes.loc["intercept"] = weights.loc["intercept"] - means @ slopes
    return slopes


def predict_linear(features: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    """Predict deflection and stress directly in physical units."""
    return features.assign(intercept=1.0) @ weights
