"""Shared transformations for beam features and targets."""

from typing import cast

import numpy as np
import pandas as pd


def positive_log(values: pd.DataFrame) -> pd.DataFrame:
    """Take natural logs, rejecting nonpositive or nonfinite values."""
    valid = (np.isfinite(values) & (values > 0)).fillna(False).all()
    if not valid.all():
        invalid = ", ".join(valid.index[~valid])
        raise ValueError(f"Logarithms require finite positive values in {invalid}.")
    # NumPy ufuncs preserve pandas labels through DataFrame.__array_ufunc__.
    return cast(pd.DataFrame, np.log(values))
