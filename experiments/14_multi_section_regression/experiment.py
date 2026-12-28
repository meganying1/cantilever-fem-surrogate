"""Fit one pair of regressions across all nine section families."""

from beam_design.ml.sections import evaluate, load_splits
from experiments.plotting import setup

from .plot import plot_section_errors  # ty: ignore[import-not-found]


def main():
    setup()
    training, validation = load_splits()
    predictions = evaluate(training, validation)
    plot_section_errors(validation, predictions["raw"])


if __name__ == "__main__":
    main()
