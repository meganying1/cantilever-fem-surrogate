"""Analytically labeled cantilevers with tip or uniformly distributed loads.

Run ``python -m beam_design.dataset`` to regenerate the full CSV and its splits.
"""

import argparse

import pandas as pd

from .common import split_dataset
from .loads import add_distributed_loads
from .rectangles import sample_uniform_rectangles
from .sections import generate


def main() -> None:
    from . import DEFAULT_PATH, DEFAULT_SIZE, LOADS_PATH

    parser = argparse.ArgumentParser(
        prog="python -m beam_design.dataset", description=__doc__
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
