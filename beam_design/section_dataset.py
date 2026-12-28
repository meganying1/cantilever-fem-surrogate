"""Compatibility imports for callers of the original section dataset module."""

from .dataset.sections import (
    DATA_PATH,
    SECTIONS,
    generate,
    sample_sections,
    split_path,
    stratified_splits,
)

__all__ = [
    "DATA_PATH",
    "SECTIONS",
    "generate",
    "sample_sections",
    "split_path",
    "stratified_splits",
]
