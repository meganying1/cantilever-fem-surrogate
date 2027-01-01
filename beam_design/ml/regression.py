"""Linear and log-linear least squares for beam features and targets."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd

from ..dataset import features_and_targets
from .preprocessing import positive_log

type InteractionTerm = tuple[str, ...]
type InteractionTerms = Sequence[InteractionTerm]


@dataclass
class FittedRegression:
    """Store coefficients and the feature transformations needed for prediction."""

    weights: pd.DataFrame
    categorical_columns: tuple[str, ...]
    log_linear: bool
    interaction_terms: tuple[InteractionTerm, ...] = ()


def _numeric_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep labels while converting mixed numeric and Boolean columns to floats."""
    values = frame.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError(f"Expected finite values in {frame.columns.tolist()}.")
    return pd.DataFrame(values, index=frame.index, columns=frame.columns)


def _interaction_name(term: InteractionTerm) -> str:
    """Validate an interaction and derive its column name in the supplied order."""
    if (
        not isinstance(term, tuple)
        or len(term) < 2
        or not all(isinstance(name, str) for name in term)
    ):
        raise ValueError(
            f"Expected a tuple of at least two feature names, got {term!r}."
        )
    return "_".join(term)


def _interaction_products(
    matrix: pd.DataFrame,
    terms: InteractionTerms | None,
) -> dict[str, pd.Series]:
    """Compute products of original features, treating (a, b) and (b, a) as duplicates.

    Repeated names represent powers, so (a, a, b) and (a, b, b) are distinct.
    """
    if terms is None:
        return {}
    if not isinstance(terms, Sequence) or isinstance(terms, (str, bytes)):
        raise ValueError("Expected a sequence of interaction tuples.")

    products: dict[str, pd.Series] = {}
    seen: set[InteractionTerm] = set()
    for term in terms:
        name = _interaction_name(term)
        missing = set(term).difference(matrix.columns)
        if missing:
            raise ValueError(f"Unknown interaction features: {sorted(missing)}")
        # Ignore factor order for duplicates, but keep repeated factors.
        key = tuple(sorted(term))
        if key in seen:
            raise ValueError(f"Duplicate interaction: {term}")
        if name in matrix.columns or name in products:
            raise ValueError(f"Interaction column already exists: {name}")
        seen.add(key)

        # Convert before multiplying so integer products cannot wrap around.
        product = matrix[term[0]].astype(float)
        for column in term[1:]:
            product = product * matrix[column].astype(float)
        if not np.isfinite(product).all():
            raise ValueError(f"Nonfinite interaction values: {name}")
        products[name] = product
    return products


def add_interactions(
    matrix: pd.DataFrame,
    interaction_terms: InteractionTerms | None = None,
) -> pd.DataFrame:
    """Append one product per interaction without modifying the input."""
    products = _interaction_products(matrix, interaction_terms)
    return matrix.assign(**products) if products else matrix


def design_matrix(
    features: pd.DataFrame,
    categorical_columns: Sequence[str] | None = None,
    interaction_terms: InteractionTerms | None = None,
) -> pd.DataFrame:
    """Build the log-linear design matrix with indicators, interactions and an intercept."""
    continuous_columns = (
        features.columns[~features.columns.isin(tuple(categorical_columns))]
        if categorical_columns
        else features.columns
    )
    matrix = features.copy()
    matrix[continuous_columns] = positive_log(matrix[continuous_columns])
    # Form t * log(r) after logging continuous features so a zero indicator stays valid.
    for name, product in _interaction_products(matrix, interaction_terms).items():
        matrix[name] = product
    matrix["intercept"] = 1.0
    return matrix


def fit(
    training: pd.DataFrame,
    *,
    feature_columns: list[str] | None = None,
    categorical_columns: Sequence[str] | None = None,
    target_columns: list[str] | None = None,
    log_linear: bool = True,
    interaction_terms: InteractionTerms | None = None,
) -> FittedRegression:
    """Fit one least-squares model per target.

    Interaction terms contain two or more feature names. Repeated names
    represent powers. For example, ("x", "x", "t") produces x²t in raw
    regression and (ln x)²t in log-linear regression when t is an indicator.

    Log-linear regression logs targets and continuous features before
    forming interactions. Raw regression forms interactions before
    standardization. Categorical indicators are never logged.
    """
    if feature_columns is None and "is_distributed" in training:
        raise ValueError(
            "Set feature_columns explicitly for load data to include or omit is_distributed."
        )
    features, targets = features_and_targets(
        training, feature_columns=feature_columns, target_columns=target_columns
    )

    for frame in (features, targets):
        if frame.empty or not frame.columns.is_unique:
            raise ValueError("Expected nonempty data with unique columns.")

    if isinstance(categorical_columns, str):
        raise ValueError("Pass categorical_columns as a sequence of column names.")
    indicators = tuple(categorical_columns or ())
    missing = set(indicators).difference(features.columns)
    if missing:
        raise ValueError(
            f"Include categorical columns in feature_columns: {sorted(missing)}"
        )

    if (
        log_linear
        and "is_distributed" in features
        and "is_distributed" not in indicators
    ):
        raise ValueError(
            "Include is_distributed in categorical_columns for log-linear regression."
        )
    if "intercept" in features:
        raise ValueError("The feature name intercept is reserved.")
    features = _numeric_frame(features)
    targets = _numeric_frame(targets)

    if log_linear:
        matrix = design_matrix(features, indicators, interaction_terms)
        weights = _fit_coefficients(matrix, positive_log(targets))
    else:
        # Each raw product needs its own mean and standard deviation.
        features = add_interactions(features, interaction_terms)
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

    return FittedRegression(
        weights=weights,
        categorical_columns=indicators,
        log_linear=log_linear,
        interaction_terms=tuple(interaction_terms or ()),
    )


def _fit_coefficients(matrix: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Solve for each target and reject designs with nonunique coefficients."""
    weights, _, rank, _ = np.linalg.lstsq(matrix, targets, rcond=None)
    if rank < matrix.shape[1]:
        raise ValueError("Training data cannot uniquely determine all coefficients.")
    return pd.DataFrame(weights, index=matrix.columns, columns=targets.columns)


def predict(
    features: pd.DataFrame,
    fitted: FittedRegression,
) -> pd.DataFrame:
    """Predict targets in physical units from the original feature columns.

    Rebuild the fitted interactions and intercept without modifying features.
    """
    weights = fitted.weights
    # Callers provide only original features. Rebuild fitted interactions below.
    interaction_columns = [_interaction_name(term) for term in fitted.interaction_terms]
    expected = weights.index.drop(["intercept", *interaction_columns])
    if not features.columns.is_unique or set(features.columns) != set(expected):
        raise ValueError(f"Expected fitted feature columns: {expected.tolist()}.")
    features = _numeric_frame(features)
    if fitted.log_linear:
        matrix = design_matrix(
            features, fitted.categorical_columns, fitted.interaction_terms
        )
        return cast(pd.DataFrame, np.exp(matrix @ weights))

    products = _interaction_products(features, fitted.interaction_terms)
    matrix = features.assign(**products, intercept=1.0)
    return cast(pd.DataFrame, matrix @ weights)
