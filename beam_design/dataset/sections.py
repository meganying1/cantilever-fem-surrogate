"""Uniform sections under downward tip loads, in the geometry module's bending plane.

Assume loading through the shear center (no twist), with lateral and torsional
bracing for the angle. All original constructor dimensions are stored in meters.
"""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .. import geometry as g
from ..analytical import bending_stress, tip_deflection
from ..loads import TipLoad
from ..material import Material
from .common import (
    DEFAULT_SIZE,
    FEATURE_COLUMNS,
    MAX_DEFLECTION_RATIO,
    MIN_SLENDERNESS,
    RANGES,
    TARGET_COLUMNS,
    split_dataset,
)
from .rectangles import sample_uniform_rectangles

SECTIONS = (
    g.Rectangle,
    g.Circle,
    g.HollowCircle,
    g.HollowRectangle,
    g.IBeam,
    g.CChannel,
    g.TSection,
    g.LSection,
    g.UChannel,
)
DATA_PATH = Path("data/uniform_sections_tip_load.csv")


def split_path(name: str) -> Path:
    return DATA_PATH.with_stem(f"{DATA_PATH.stem}_{name}")


def _draw(rng: np.random.Generator, name: str) -> float:
    low, high = RANGES[name]
    return np.exp(rng.uniform(np.log(low), np.log(high)))


def _section(
    kind: type[g.CrossSection], height: float, rng: np.random.Generator
) -> g.CrossSection:
    if kind is g.Circle:
        return kind(height)
    if kind is g.HollowCircle:
        return kind(height, height * rng.uniform(0.5, 0.85))
    width = height * rng.uniform(0.5, 1.5)
    if kind in (g.IBeam, g.CChannel, g.TSection):
        return kind(
            width,
            height,
            height * rng.uniform(0.08, 0.22),
            width * rng.uniform(0.1, 0.25),
        )
    if kind in (g.HollowRectangle, g.LSection, g.UChannel):
        return kind(width, height, min(width, height) * rng.uniform(0.08, 0.22))
    raise ValueError(f"Unsupported section family: {kind.__name__}")


def _sample_family(
    kind: type[g.CrossSection], n: int, rng: np.random.Generator
) -> pd.DataFrame:
    rows: list[dict[str, str | float]] = []
    while len(rows) < n:
        length = _draw(rng, "length_m")
        height = _draw(rng, "height_m")
        if length < MIN_SLENDERNESS * height:
            continue
        section = _section(kind, height, rng)
        beam = g.Beam(length, section)
        load = TipLoad(_draw(rng, "force_n"))
        material = Material(_draw(rng, "youngs_modulus_pa"))
        tip = tip_deflection(beam, material, load)
        if tip > MAX_DEFLECTION_RATIO * length:
            continue
        # Uniform I and c, so the largest moment at the wall sets peak stress.
        rows.append(
            {
                "section": kind.__name__,
                **{f"{k}_m": v for k, v in asdict(section).items()},
                "length_m": length,
                "inertia_m4": section.inertia,
                "extreme_fiber_m": abs(section.extreme_fiber_offset),
                "force_n": load.force_n,
                "youngs_modulus_pa": material.youngs_modulus,
                "tip_deflection_m": tip,
                "peak_stress_pa": abs(bending_stress(beam, load, 0.0)),
            }
        )
    return pd.DataFrame(rows)


def sample_sections(n: int = DEFAULT_SIZE, seed: int = 0) -> pd.DataFrame:
    rectangles = sample_uniform_rectangles(n, seed).assign(section="Rectangle")
    streams = np.random.SeedSequence(seed).spawn(len(SECTIONS) - 1)
    families = [
        _sample_family(kind, n, np.random.default_rng(stream))
        for kind, stream in zip(SECTIONS[1:], streams, strict=True)
    ]
    data = pd.concat([rectangles, *families], ignore_index=True)
    values = data[FEATURE_COLUMNS + TARGET_COLUMNS].to_numpy()
    if (
        not (np.isfinite(values) & (values > 0)).all()
        or data.duplicated(FEATURE_COLUMNS).any()
    ):
        raise ValueError("Expected finite positive values and distinct feature rows.")
    return data


def stratified_splits(
    data: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    groups = [
        split_dataset(group, seed + i)
        for i, (_, group) in enumerate(data.groupby("section", sort=False))
    ]
    return tuple(pd.concat(parts) for parts in zip(*groups, strict=True))


def generate() -> None:
    data = sample_sections()
    DATA_PATH.parent.mkdir(exist_ok=True)
    data.to_csv(DATA_PATH, index=False)
    for name, split in zip(
        ("train", "validation", "test"), stratified_splits(data), strict=True
    ):
        split.to_csv(split_path(name), index=False)
