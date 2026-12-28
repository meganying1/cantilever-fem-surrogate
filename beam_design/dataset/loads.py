"""Pair solid rectangles under equal total tip and distributed forces."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..analytical import bending_stress, tip_deflection
from ..geometry import Beam, Rectangle
from ..loads import DistributedLoad
from ..material import Material
from .common import DERIVED_COLUMNS, RANGES

LOADS_PATH = Path("data") / "uniform_rectangles_all_loads.csv"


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
