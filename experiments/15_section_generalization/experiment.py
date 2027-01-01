"""Transfer from rectangles to eight unseen families on the same validation rows."""

import pandas as pd

from beam_design.dataset import FEATURE_COLUMNS, TARGET_COLUMNS
from beam_design.ml.evaluation import validate_predictions
from beam_design.ml.sections import coverage, evaluate, load_splits


def balanced_sample(training: pd.DataFrame, size: int, seed: int = 15) -> pd.DataFrame:
    groups = list(training.groupby("section", sort=False))
    count, extra = divmod(size, len(groups))
    return pd.concat(
        [
            group.sample(n=count + int(i < extra), random_state=seed + i)
            for i, (_, group) in enumerate(groups)
        ]
    )


def training_sets(training: pd.DataFrame) -> dict[str, pd.DataFrame]:
    rectangles = training[training.section == "Rectangle"]
    return {
        "rectangles": rectangles,
        "mixed equal size": balanced_sample(training, len(rectangles)),
        "mixed full": training,
    }


def error_summary(actual: pd.DataFrame, predicted: pd.DataFrame) -> pd.DataFrame:
    """Per-target errors in mm and MPa on matching validation rows."""
    validate_predictions(actual, predicted)
    absolute = (actual - predicted).abs() * [1e3, 1e-6]
    return pd.DataFrame(
        {
            "MAE": absolute.mean(),
            "RMSE": (absolute**2).mean() ** 0.5,
            "Median AE": absolute.median(),
            "P95 AE": absolute.quantile(0.95),
        },
        index=TARGET_COLUMNS,
    ).rename(
        index=dict(
            zip(TARGET_COLUMNS, ["Deflection (mm)", "Stress (MPa)"], strict=True)
        )
    )


def coverage_metrics(
    actual: pd.DataFrame, predicted: pd.DataFrame, groups: pd.Series
) -> pd.DataFrame:
    """Compare physical and percentage errors using the same beams per region."""
    validate_predictions(actual, predicted)
    if not actual.index.equals(groups.index) or groups.isna().any():
        raise ValueError("Targets, predictions and coverage groups must align.")
    if (actual == 0).any().any():
        raise ValueError("Percentage errors require nonzero targets.")
    magnitude = actual[TARGET_COLUMNS].abs()
    absolute = (predicted[TARGET_COLUMNS] - actual[TARGET_COLUMNS]).abs()
    mae = absolute.groupby(groups, sort=False).mean()
    relative = (absolute / magnitude).groupby(groups, sort=False)
    # NMAE normalizes after aggregation. MdAPE normalizes each beam first.
    return pd.concat(
        {
            "MAE": mae * [1e3, 1e-6],
            "NMAE (%)": 100 * mae / magnitude.groupby(groups, sort=False).mean(),
            "MdAPE (%)": 100 * relative.median(),
            "Max relative error": relative.max(),
        },
        axis=1,
    ).rename(
        columns=dict(zip(TARGET_COLUMNS, ["Deflection", "Stress"], strict=True)),
        level=1,
    )


def main() -> None:
    training, validation = load_splits()
    cohorts = training_sets(training)
    rectangles = cohorts["rectangles"]
    predictions = {}
    for name, train in cohorts.items():
        print(name)
        for model, pred in evaluate(train, validation).items():
            predictions[f"{name} {model}"] = pred

    x, y = rectangles[FEATURE_COLUMNS], validation[FEATURE_COLUMNS]
    print("\nRectangle bounds and counts outside each range (overlap possible)")
    print(x.agg(["min", "max"]).to_string())
    print(((y < x.min()) | (y > x.max())).groupby(validation.section).sum().to_string())
    unseen = validation.section != "Rectangle"
    actual = validation.loc[unseen, TARGET_COLUMNS]
    print("\nRectangle-only training, nonrectangular validation MAE (mm, MPa)")
    for model in ("raw", "log"):
        residual = predictions[f"rectangles {model}"].loc[unseen] - actual
        print(model, (residual.abs().mean() * [1e3, 1e-6]).to_list())
    print("\nRaw validation errors on nonrectangular beams")
    for name in cohorts:
        print(name)
        print(
            error_summary(actual, predictions[f"{name} raw"].loc[unseen])
            .round(4)
            .to_string()
        )
    for model in ("raw", "log"):
        support = coverage(rectangles, validation, log=model == "log")
        print(f"\n{model} space relative to rectangle training")
        print(pd.crosstab(validation.section, support).to_string())
        subset = {
            name: p.loc[unseen]
            for name, p in predictions.items()
            if name.endswith(model)
        }
        print(
            "Nonrectangular validation beams grouped by rectangle training coverage. MAE in mm and MPa."
        )
        metrics = pd.concat(
            {
                name: coverage_metrics(actual, pred, support[unseen])
                for name, pred in subset.items()
            },
            names=["Fit", "Region"],
        )
        print(metrics.to_string(float_format="{:.5g}".format))


if __name__ == "__main__":
    main()
