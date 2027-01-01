"""Compare log-linear feature choices for solid rectangles and circles."""

import pandas as pd

from beam_design.dataset import FEATURE_COLUMNS, TARGET_COLUMNS
from beam_design.ml.regression import fit, predict
from beam_design.ml.sections import errors, load_splits

DIMENSIONS = ["length_m", "width_m", "height_m", "force_n", "youngs_modulus_pa"]
MODELS = {
    "Section properties": FEATURE_COLUMNS,
    "Dimensions": DIMENSIONS,
    "Dimensions + shape": [*DIMENSIONS, "is_circle"],
}


def prepare(data: pd.DataFrame) -> pd.DataFrame:
    """Use the bounding box of each solid section, preserving the split indices."""
    rows = data.loc[data.section.isin(["Rectangle", "Circle"])].copy()
    circle = rows.section == "Circle"
    for column in ("width_m", "height_m"):
        rows.loc[circle, column] = rows.loc[circle, "diameter_m"]
    rows["is_circle"] = circle.astype(int)
    return rows


def compare(
    training: pd.DataFrame, validation: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions = {}
    weights = {}
    for name, columns in MODELS.items():
        fitted = fit(
            training,
            feature_columns=columns,
            categorical_columns=["is_circle"] if "is_circle" in columns else None,
        )
        predictions[name] = predict(validation[columns], fitted)
        weights[name] = fitted.weights
    metrics = errors(validation[TARGET_COLUMNS], predictions, validation.section)
    return pd.concat(weights, names=["model", "feature"]), metrics


def main() -> None:
    training, validation = map(prepare, load_splits())
    weights, metrics = compare(training, validation)
    print(
        pd.DataFrame(
            {
                "train": training.section.value_counts(),
                "validation": validation.section.value_counts(),
            }
        )
    )
    print(weights.to_string(float_format="{:.9g}".format))
    print(metrics.to_string(float_format="{:.6g}".format))


if __name__ == "__main__":
    main()
