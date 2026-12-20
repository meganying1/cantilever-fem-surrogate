"""Log-linear least squares for positive beam features and targets."""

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
    weights, _, rank, _ = np.linalg.lstsq(matrix, np.log(targets), rcond=None)
    if rank < matrix.shape[1]:
        raise ValueError("Training data cannot uniquely determine all coefficients.")
    return pd.DataFrame(weights, index=matrix.columns, columns=targets.columns)


def predict(features: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    """Convert predicted log values back to meters and pascals."""
    return np.exp(design_matrix(features) @ weights)
