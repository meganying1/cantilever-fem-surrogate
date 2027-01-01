"""Uniform sections under downward tip loads, in the geometry module's bending plane.

Assume loading through the shear center (no twist), with lateral and torsional
bracing for the angle. All original constructor dimensions are stored in meters.
"""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .. import geometry as g
from .._validation import require_positive_integer
from ..loads import TipLoad
from ..material import Material
from .common import (
    DEFAULT_SIZE,
    MAX_DEFLECTION_RATIO,
    MIN_SLENDERNESS,
    RANGES,
    calculate_derived_values,
    split_dataset,
    validate_dataset,
)
from .common import (
    split_path as _split_path,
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
WIDTH_HEIGHT_RATIO = (0.5, 1.5)
WALL_THICKNESS_RATIO = (0.08, 0.22)
DATA_PATH = Path("data/uniform_sections_tip_load.csv")


def split_path(name: str) -> Path:
    return _split_path(DATA_PATH, name)


def _draw(rng: np.random.Generator, name: str) -> float:
    low, high = RANGES[name]
    return np.exp(rng.uniform(np.log(low), np.log(high)))


def _section_variants(
    kind: type[g.CrossSection],
    height: float,
    rng: np.random.Generator,
    thickness_bounds: np.ndarray | None = None,
) -> list[g.CrossSection]:
    """Return one section or a group ordered by decreasing tip deflection."""
    if kind is g.Circle:
        return [kind(height)]
    if kind is g.HollowCircle:
        return [kind(height, height * rng.uniform(0.5, 0.85))]

    width = height * rng.uniform(*WIDTH_HEIGHT_RATIO)
    if kind in (g.IBeam, g.CChannel, g.TSection):
        flange = height * rng.uniform(0.08, 0.22)
        web = width * rng.uniform(0.1, 0.25)
        return [kind(width, height, flange, web)]

    if kind is g.HollowRectangle and thickness_bounds is not None:
        ratios = rng.uniform(thickness_bounds[:-1], thickness_bounds[1:])
        return [
            g.HollowRectangle(width, height, wall_thickness=float(t))
            for t in ratios * min(width, height)
        ]
    if kind in (g.HollowRectangle, g.LSection, g.UChannel):
        thickness = min(width, height) * rng.uniform(*WALL_THICKNESS_RATIO)
        return [kind(width, height, thickness)]
    raise ValueError(f"Unsupported section family: {kind.__name__}")


def _sample_family(
    kind: type[g.CrossSection],
    n: int | np.integer,
    rng: np.random.Generator,
    *,
    n_thicknesses: int | np.integer = 1,
) -> pd.DataFrame:
    """Sample n base designs, accepting or rejecting all variants together."""
    require_positive_integer("n", n)
    require_positive_integer("n_thicknesses", n_thicknesses)
    n, n_thicknesses = int(n), int(n_thicknesses)
    bounds = None
    if n_thicknesses > 1:
        if kind is not g.HollowRectangle:
            raise ValueError("Multiple thicknesses require hollow rectangles.")
        bounds = np.linspace(*WALL_THICKNESS_RATIO, n_thicknesses + 1)

    rows: list[dict[str, str | float]] = []
    while len(rows) < n * n_thicknesses:
        length = _draw(rng, "length_m")
        height = _draw(rng, "height_m")
        if length < MIN_SLENDERNESS * height:
            continue
        sections = _section_variants(kind, height, rng, bounds)
        load = TipLoad(_draw(rng, "force_n"))
        material = Material(_draw(rng, "youngs_modulus_pa"))
        for i, section in enumerate(sections):
            beam = g.Beam(length, section)
            derived_values = calculate_derived_values(beam, load, material)
            # The thinnest wall gives the largest deflection at fixed load and material.
            if (
                i == 0
                and derived_values.tip_deflection_m > MAX_DEFLECTION_RATIO * length
            ):
                break
            rows.append(
                {
                    "section": kind.__name__,
                    **{f"{k}_m": v for k, v in asdict(section).items()},
                    "length_m": length,
                    "force_n": load.force_n,
                    "youngs_modulus_pa": material.youngs_modulus,
                    **asdict(derived_values),
                }
            )
    return pd.DataFrame(rows)


def sample_hollow_rectangles(
    n: int | np.integer = DEFAULT_SIZE,
    seed: int = 0,
) -> pd.DataFrame:
    """Return five wall thicknesses for each of n hollow rectangle designs."""
    rng = np.random.default_rng(seed)
    data = _sample_family(g.HollowRectangle, n, rng, n_thicknesses=5)
    validate_dataset(data)
    return data


def sample_sections(n: int = DEFAULT_SIZE, seed: int = 0) -> pd.DataFrame:
    rectangles = sample_uniform_rectangles(n, seed).assign(section="Rectangle")
    streams = np.random.SeedSequence(seed).spawn(len(SECTIONS) - 1)
    families = [
        _sample_family(kind, n, np.random.default_rng(stream))
        for kind, stream in zip(SECTIONS[1:], streams, strict=True)
    ]
    data = pd.concat([rectangles, *families], ignore_index=True)
    validate_dataset(data)
    return data


def stratified_splits(
    data: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split each family 70/20/10 while keeping thickness variants together."""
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
