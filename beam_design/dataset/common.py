"""Sampling bounds, physical validity checks, feature selection and splits."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..analytical import bending_stress, tip_deflection
from ..geometry import Beam
from ..loads import Load
from ..material import Material

# (low, high) in SI units, sampled log-uniformly.
RANGES = {
    "length_m": (0.1, 1.0),
    "width_m": (0.005, 0.05),
    "height_m": (0.005, 0.1),
    "force_n": (1.0, 100.0),
    "youngs_modulus_pa": (10e9, 200e9),
}
MIN_SLENDERNESS = 10  # length / height
# TODO: Compare linear and geometrically nonlinear tip deflections across
# deflection-to-length ratios to choose this cutoff based on prediction error.
MAX_DEFLECTION_RATIO = 0.1  # tip deflection / length
TARGET_COLUMNS = ["tip_deflection_m", "peak_stress_pa"]
DERIVED_COLUMNS = ["inertia_m4", "extreme_fiber_m", *TARGET_COLUMNS]
FEATURE_COLUMNS = [
    "length_m",
    "inertia_m4",
    "extreme_fiber_m",
    "force_n",
    "youngs_modulus_pa",
]
DEFAULT_SIZE = 1000


@dataclass(frozen=True)
class DerivedValues:
    inertia_m4: float
    extreme_fiber_m: float
    tip_deflection_m: float
    peak_stress_pa: float


def split_path(base_path: Path, name: str) -> Path:
    """Return the CSV path for a named split alongside base_path."""
    return base_path.with_stem(f"{base_path.stem}_{name}")


def features_and_targets(
    data: pd.DataFrame,
    *,
    feature_columns: list[str] | None = None,
    target_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select feature and target columns, defaulting to the original beam inputs and outputs."""
    if feature_columns is None:
        feature_columns = FEATURE_COLUMNS
    if target_columns is None:
        target_columns = TARGET_COLUMNS
    overlap = set(feature_columns).intersection(target_columns)
    if overlap:
        raise ValueError(f"Features and targets must be disjoint: {sorted(overlap)}")
    return data[feature_columns], data[target_columns]


def validate_dataset(data: pd.DataFrame) -> None:
    """Check physical features and targets for a single load case."""
    values = data[FEATURE_COLUMNS + TARGET_COLUMNS].to_numpy(
        dtype=float, na_value=np.nan
    )
    if not (np.isfinite(values) & (values > 0)).all():
        raise ValueError("Expected finite positive features and targets.")
    if data.duplicated(FEATURE_COLUMNS).any():
        raise ValueError("Expected distinct feature rows.")


def split_dataset(
    data: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split designs 70/20/10, keeping load or wall thickness variants together."""
    group_columns = None
    if "wall_thickness_m" in data and data.wall_thickness_m.notna().any():
        # Inertia changes with the wall. Group by the fixed outer dimensions instead.
        group_columns = [
            "length_m",
            "width_m",
            "height_m",
            "force_n",
            "youngs_modulus_pa",
        ]
        if "section" in data:
            group_columns.append("section")
        if not data.duplicated(group_columns).any():
            group_columns = None
    elif "is_distributed" in data:
        group_columns = FEATURE_COLUMNS

    groups = None
    designs = data
    if group_columns is not None:
        groups = data.groupby(group_columns, sort=False, dropna=False).ngroup()
        designs = groups.drop_duplicates()
    designs = designs.sample(frac=1, random_state=seed)

    train_end = round(0.7 * len(designs))
    validation_end = round(0.9 * len(designs))
    splits = (
        designs.iloc[:train_end],
        designs.iloc[train_end:validation_end],
        designs.iloc[validation_end:],
    )
    if groups is not None:
        return tuple(data.loc[groups.isin(split)] for split in splits)
    return splits


def valid_designs(batch: pd.DataFrame) -> pd.Series:
    """Keep slender beams with small deflections for the Euler-Bernoulli labels."""
    slender = batch.length_m >= MIN_SLENDERNESS * batch.height_m
    small = batch.tip_deflection_m <= MAX_DEFLECTION_RATIO * batch.length_m
    return slender & small


def calculate_derived_values(
    beam: Beam,
    load: Load,
    material: Material,
) -> DerivedValues:
    tip = tip_deflection(beam, material, load)
    section = beam.cross_section
    inertia = section.inertia
    extreme_fiber = abs(section.extreme_fiber_offset)
    stress = abs(bending_stress(beam, load, 0.0))
    return DerivedValues(
        inertia_m4=inertia,
        extreme_fiber_m=extreme_fiber,
        tip_deflection_m=tip,
        peak_stress_pa=stress,
    )
