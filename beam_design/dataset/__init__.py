"""Public interface for beam datasets."""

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
    valid_designs,
)
from .loads import LOADS_PATH, add_distributed_loads
from .rectangles import DEFAULT_PATH, sample_candidates, sample_uniform_rectangles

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
    "valid_designs",
]


def main() -> None:
    """Run the dataset command through the original Python entry point."""
    from .__main__ import main as run

    run()
