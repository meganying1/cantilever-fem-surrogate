"""Public interface for beam datasets."""

import argparse

import pandas as pd

from .common import (
    DEFAULT_SIZE,
    DERIVED_COLUMNS,
    FEATURE_COLUMNS,
    MAX_DEFLECTION_RATIO,
    MIN_SLENDERNESS,
    RANGES,
    TARGET_COLUMNS,
    features_and_targets,
    split_dataset,
    split_path,
    valid_designs,
)
from .loads import LOADS_PATH, add_distributed_loads
from .rectangles import DEFAULT_PATH, sample_candidates, sample_uniform_rectangles
from .sections import generate as generate_sections

__all__ = [
    "DEFAULT_PATH",
    "DEFAULT_SIZE",
    "DERIVED_COLUMNS",
    "FEATURE_COLUMNS",
    "LOADS_PATH",
    "MAX_DEFLECTION_RATIO",
    "MIN_SLENDERNESS",
    "RANGES",
    "TARGET_COLUMNS",
    "add_distributed_loads",
    "features_and_targets",
    "main",
    "sample_candidates",
    "sample_uniform_rectangles",
    "split_dataset",
    "split_path",
    "valid_designs",
]


def main() -> None:
    """Regenerate the rectangular, load-pair, or nine-section CSV datasets."""
    parser = argparse.ArgumentParser(
        prog="python -m beam_design.dataset",
        description="Analytically labeled cantilevers with tip or uniformly distributed loads.",
    )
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
        generate_sections()
        return
    path = LOADS_PATH if args.loads else DEFAULT_PATH
    path.parent.mkdir(exist_ok=True)
    data = sample_uniform_rectangles(DEFAULT_SIZE)
    names = ("train", "validation", "test")
    processed_splits = []
    # Split beams first so both load cases for a beam stay in the same split.
    for name, split in zip(names, split_dataset(data), strict=True):
        if args.loads:
            split = add_distributed_loads(split)
        processed_splits.append(split)
        split.to_csv(split_path(path, name), index=False)
    final_data = pd.concat(processed_splits, ignore_index=True) if args.loads else data
    final_data.to_csv(path, index=False)
