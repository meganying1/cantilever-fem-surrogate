"""Fit one pair of regressions across all nine section families."""

from importlib import import_module

from beam_design.ml.sections import evaluate, load_splits
from experiments.plotting import setup

plot_section_errors = import_module(
    "experiments.14_multi_section_regression.plot"
).plot_section_errors


def main() -> None:
    setup()
    training, validation = load_splits()
    predictions = evaluate(training, validation)
    plot_section_errors(validation, predictions["raw"])


if __name__ == "__main__":
    main()
