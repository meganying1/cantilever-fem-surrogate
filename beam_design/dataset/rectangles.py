"""Solid rectangular cantilevers with a tip load."""

from pathlib import Path

import numpy as np
import pandas as pd

from .._validation import require_positive_integer
from ..geometry import Beam, Rectangle
from ..loads import TipLoad
from ..material import Material
from .common import (
    DERIVED_COLUMNS,
    RANGES,
    calculate_derived_values,
    valid_designs,
)

DEFAULT_PATH = Path("data") / "uniform_rectangles_tip_load.csv"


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
    columns = ["length_m", "width_m", "height_m", "force_n", "youngs_modulus_pa"]
    labels = [
        _label(length, width, height, force, modulus)
        for length, width, height, force, modulus in designs[columns].itertuples(
            index=False, name=None
        )
    ]
    return pd.concat([designs, pd.DataFrame(labels, columns=DERIVED_COLUMNS)], axis=1)


def _label(
    length: float, width: float, height: float, force: float, modulus: float
) -> tuple[float, float, float, float]:
    beam = Beam(length=length, cross_section=Rectangle(width=width, height=height))
    derived = calculate_derived_values(
        beam, TipLoad(force), Material(youngs_modulus=modulus)
    )
    return (
        derived.inertia_m4,
        derived.extreme_fiber_m,
        derived.tip_deflection_m,
        derived.peak_stress_pa,
    )
