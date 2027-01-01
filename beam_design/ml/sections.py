"""Shared validation and feature support checks for uniform sections."""

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

from ..dataset import FEATURE_COLUMNS, TARGET_COLUMNS, features_and_targets
from ..dataset.sections import split_path
from .evaluation import regression_metrics
from .preprocessing import positive_log
from .regression import fit, predict

THEORY = pd.DataFrame(
    [[3, -1, 0, 1, -1, -np.log(3)], [1, -1, 1, 1, 0, 0]],
    index=TARGET_COLUMNS,
    columns=[*FEATURE_COLUMNS, "intercept"],
).T


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    training, validation = (
        pd.read_csv(split_path(name)) for name in ("train", "validation")
    )
    for data in (training, validation):
        values = data[FEATURE_COLUMNS + TARGET_COLUMNS].to_numpy()
        if not (np.isfinite(values) & (values > 0)).all():
            raise ValueError("Logs require positive finite features and targets.")
    return training, validation


def evaluate(
    training: pd.DataFrame, validation: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    x, actual = features_and_targets(validation)
    fitted = fit(training)
    predictions = {
        "raw": predict(x, fit(training, log_linear=False)),
        "log": predict(x, fitted),
    }
    print(f"\nTraining rows: {len(training)}. Fitted and theoretical log coefficients")
    print(
        pd.concat({"fit": fitted.weights, "theory": THEORY}, axis=1).to_string(
            float_format="{:.9g}".format
        )
    )
    print(
        errors(actual, predictions, validation.section).to_string(
            float_format="{:.5g}".format
        )
    )
    return predictions


def errors(
    actual: pd.DataFrame, predictions: dict[str, pd.DataFrame], groups: pd.Series
) -> pd.DataFrame:
    """Use exactly the same rows for each model within a group."""
    rows = {"Overall": actual.index, **groups.groupby(groups, sort=False).groups}
    metrics = {
        (group, model): regression_metrics(actual.loc[idx], pred.loc[idx])
        for group, idx in rows.items()
        for model, pred in predictions.items()
    }
    return (
        pd.concat(metrics)
        .rename_axis(["group", "model", "target"])[["MAE (SI)", "Max relative error"]]
        .unstack()
    )


def coverage(
    training: pd.DataFrame, validation: pd.DataFrame, *, log: bool
) -> pd.Series:
    """Compare coordinate bounds with the joint convex hull in the chosen space."""
    x = training[FEATURE_COLUMNS]
    y = validation[FEATURE_COLUMNS]
    if log:
        x, y = positive_log(x), positive_log(y)
    elif not (
        np.isfinite(x.to_numpy(dtype=float, na_value=np.nan)).all()
        and np.isfinite(y.to_numpy(dtype=float, na_value=np.nan)).all()
    ):
        raise ValueError("Features must be finite.")
    low, high = x.min(), x.max()
    span = high - low
    if (span <= 0).any():
        raise ValueError("Training features must have positive range.")
    # Unit ranges improve hull conditioning without changing convex membership.
    hull = ConvexHull((x - low) / span)
    normals = hull.equations[:, :-1]
    offsets = hull.equations[:, -1]
    points = ((y - low) / span).to_numpy()
    inside = np.ones(len(y), dtype=bool)
    for start in range(0, len(points), 128):
        batch = points[start : start + 128]
        inside[start : start + 128] = (batch @ normals.T + offsets <= 1e-10).all(axis=1)
    outside = ((y < low) | (y > high)).any(axis=1)
    return pd.Series(
        np.select(
            [outside, inside], ["outside ranges", "inside hull"], default="ranges only"
        ),
        index=y.index,
        name="coverage",
    )
