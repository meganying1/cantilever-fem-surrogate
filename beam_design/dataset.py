"""Analytically labeled cantilevers with tip or uniformly distributed loads.

Run ``python -m beam_design.dataset`` to regenerate the full CSV and its splits.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ._validation import require_positive_integer
from .analytical import bending_stress, tip_deflection
from .geometry import Beam, Rectangle
from .loads import DistributedLoad, TipLoad
from .material import Material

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
DEFAULT_PATH = Path("data") / "uniform_rectangles_tip_load.csv"
LOADS_PATH = Path("data") / "uniform_rectangles_all_loads.csv"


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


def split_dataset(
    data: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split designs 70/20/10, keeping both load cases for each beam together."""
    groups = None
    designs = data
    if "is_distributed" in data:
        groups = data.groupby(FEATURE_COLUMNS, sort=False, dropna=False).ngroup()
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


def sample_uniform_rectangles(n: int, seed: int = 0) -> pd.DataFrame:
    """Return n sampled designs with I, c, tip deflection and peak stress magnitude."""
    require_positive_integer("n", n)
    rng = np.random.default_rng(seed)
    batches = []
    kept = 0
    while kept < n:
        batch = sample_candidates(rng, n - kept)
        batch = batch[valid_designs(batch)]
        batches.append(batch)
        kept += len(batch)
    return pd.concat(batches, ignore_index=True)


def valid_designs(batch: pd.DataFrame) -> pd.Series:
    """Keep slender beams with small deflections for the Euler-Bernoulli labels."""
    slender = batch.length_m >= MIN_SLENDERNESS * batch.height_m
    small = batch.tip_deflection_m <= MAX_DEFLECTION_RATIO * batch.length_m
    return slender & small


def sample_candidates(
    rng: np.random.Generator,
    n: int,
    *,
    length_range: tuple[float, float] = RANGES["length_m"],
) -> pd.DataFrame:
    """Draw labeled candidates before applying the beam theory validity limits."""
    ranges = {**RANGES, "length_m": length_range}
    # Log-uniform sampling covers each factor of 10 equally, which suits power laws
    # like δ = F L³ / (3 E I). Uniform sampling would leave small beams sparse.
    designs = pd.DataFrame(
        {
            name: np.exp(rng.uniform(np.log(low), np.log(high), n))
            for name, (low, high) in ranges.items()
        }
    )
    labels = [
        _label(
            row.length_m, row.width_m, row.height_m, row.force_n, row.youngs_modulus_pa
        )
        for row in designs.itertuples(index=False)
    ]
    return pd.concat([designs, pd.DataFrame(labels, columns=DERIVED_COLUMNS)], axis=1)


def _label(
    length: float, width: float, height: float, force: float, modulus: float
) -> tuple[float, float, float, float]:
    section = Rectangle(width=width, height=height)
    beam = Beam(length=length, cross_section=section)
    load = TipLoad(force)
    # Both load cases peak at the clamp for a uniform section.
    peak_stress = bending_stress(beam, load, 0.0)
    return (
        section.inertia,
        section.extreme_fiber_offset,
        tip_deflection(beam, Material(youngs_modulus=modulus), load),
        abs(peak_stress),
    )


def add_distributed_loads(data: pd.DataFrame) -> pd.DataFrame:
    """Pair each tip-loaded solid rectangle with a uniform load of equal total force."""
    if "is_distributed" in data:
        raise ValueError("Expected tip-load data without an is_distributed column.")
    if "section" in data and not data["section"].eq("Rectangle").fillna(False).all():
        raise ValueError("Distributed load generation requires solid rectangles.")
    missing = set(RANGES).union(DERIVED_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"Missing rectangular beam columns: {sorted(missing)}")
    if not (
        np.allclose(
            data.inertia_m4, data.width_m * data.height_m**3 / 12, rtol=1e-9, atol=0
        )
        and np.allclose(data.extreme_fiber_m, data.height_m / 2, rtol=1e-9, atol=0)
    ):
        raise ValueError("Section properties must match a solid rectangle.")

    inputs = data[list(RANGES)].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(inputs).all() or (inputs <= 0).any():
        raise ValueError(
            "Expected positive finite beam dimensions, total force and modulus."
        )

    data_tip = data.assign(is_distributed=0)
    data_distributed = data.assign(is_distributed=1)

    peak_stresses = []
    tip_deflections = []

    for row in data_distributed.itertuples(index=False):
        width, height, length, force, modulus = (
            row.width_m,
            row.height_m,
            row.length_m,
            row.force_n,
            row.youngs_modulus_pa,
        )
        section = Rectangle(width=width, height=height)
        beam = Beam(length=length, cross_section=section)
        # Keep F in the dataset and use w = F/L in N/m for the uniform load.
        load = DistributedLoad(force / length)
        peak_stress = bending_stress(beam, load, 0.0)

        peak_stresses.append(abs(peak_stress))
        tip_deflections.append(
            tip_deflection(beam, Material(youngs_modulus=modulus), load)
        )

    data_distributed["peak_stress_pa"] = peak_stresses
    data_distributed["tip_deflection_m"] = tip_deflections

    return pd.concat([data_tip, data_distributed], ignore_index=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--sections",
        action="store_true",
        help="Generate the nine-section dataset only.",
    )
    modes.add_argument(
        "--loads",
        action="store_true",
        help="Generate dataset with concentrated and distributed loads.",
    )
    args = parser.parse_args()
    if args.sections:
        from .section_dataset import generate

        generate()
        return
    path = LOADS_PATH if args.loads else DEFAULT_PATH
    path.parent.mkdir(exist_ok=True)
    data = sample_uniform_rectangles(DEFAULT_SIZE)
    names = ("train", "validation", "test")
    processed_splits = []
    # Split beams first so both load cases for a beam stay in the same split.
    for name, split in zip(names, split_dataset(data), strict=True):
        split_path = path.with_stem(f"{path.stem}_{name}")
        if args.loads:
            split = add_distributed_loads(split)
        processed_splits.append(split)
        split.to_csv(split_path, index=False)
    final_data = pd.concat(processed_splits, ignore_index=True) if args.loads else data
    final_data.to_csv(path, index=False)


if __name__ == "__main__":
    main()
