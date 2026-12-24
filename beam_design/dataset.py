"""Uniform rectangular cantilevers under a tip load, labeled analytically.

Run ``python -m beam_design.dataset`` to regenerate the full CSV and its splits.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ._validation import require_positive_integer
from .analytical import peak_bending_stress, tip_deflection
from .geometry import Beam, Rectangle
from .loads import TipLoad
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
    return data[feature_columns], data[target_columns]


def split_dataset(
    data: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Shuffle whole rows and return training (70%), validation (20%) and test (10%)."""
    shuffled = data.sample(frac=1, random_state=seed)
    train_end = round(0.7 * len(data))
    validation_end = round(0.9 * len(data))
    return (
        shuffled.iloc[:train_end],
        shuffled.iloc[train_end:validation_end],
        shuffled.iloc[validation_end:],
    )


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
    _, peak_stress = peak_bending_stress(beam, load)
    return (
        section.inertia,
        section.extreme_fiber_offset,
        tip_deflection(beam, Material(youngs_modulus=modulus), load),
        abs(peak_stress),
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sections",
        action="store_true",
        help="Generate the nine-section dataset only.",
    )
    if parser.parse_args().sections:
        from .section_dataset import generate

        generate()
        return
    DEFAULT_PATH.parent.mkdir(exist_ok=True)
    data = sample_uniform_rectangles(DEFAULT_SIZE)
    data.to_csv(DEFAULT_PATH, index=False)
    names = ("train", "validation", "test")
    for name, split in zip(names, split_dataset(data), strict=True):
        path = DEFAULT_PATH.with_stem(f"{DEFAULT_PATH.stem}_{name}")
        split.to_csv(path, index=False)


if __name__ == "__main__":
    main()
