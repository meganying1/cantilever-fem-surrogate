"""How well do surrogates predict peak stress when the maximum leaves the clamp?"""

from importlib import import_module

import numpy as np
import pandas as pd
import torch

from beam_design import fem
from beam_design.ml import neural_network as nn
from beam_design.ml.preprocessing import positive_log

base = import_module("experiments.26_fem_surrogate.experiment")
TRAIN_MIN = 0.25
THRESHOLD = 0.5
ELEMENTS = 128
SEEDS = (0, 1, 2)


def designs() -> pd.DataFrame:
    """Reserve the transition and both neighboring regimes for interpolation tests."""
    lengths = base.designs()[["length_m", "split"]].drop_duplicates()
    lengths = lengths.replace({"split": {"familiar": "test"}})
    train = np.linspace(TRAIN_MIN, 1.0, 20)
    step = np.diff(train)
    valid = train[:-1] + step / 4
    outside = np.linspace(0.15, TRAIN_MIN, 8, endpoint=False)
    test = np.sort(np.r_[outside, train[:-1] + step / 2, THRESHOLD, 0.49, 0.51])
    frames = []
    for split, ratios in (
        ("training", train),
        ("validation", valid),
        ("test", test),
    ):
        subset = lengths.loc[lengths.split == split, ["length_m"]]
        frames.append(
            subset.merge(pd.DataFrame({"height_ratio": ratios}), how="cross").assign(
                split=split
            )
        )
    return pd.concat(frames, ignore_index=True)


def root_stress(length):
    """Clamp stress magnitude in Pa for the fixed root section and tip force."""
    return abs(base.LOAD.force_n) * length * base.ROOT.height / (2 * base.ROOT.inertia)


def reference_factor(ratio):
    """Evaluate the Experiment 09 stress profile at its analytical maximum."""
    r = np.minimum(ratio, THRESHOLD)
    return 1 / (4 * r * (1 - r))


def fem_peak(length: float, ratio: float, elements: int) -> float:
    beam = base.make_beam(length, ratio)
    solution = fem.solve_cantilever(beam, base.MATERIAL, base.LOAD, elements)
    positions = np.linspace(0, length, 8 * elements + 1)
    stress = fem.stress_profile(beam, base.MATERIAL, solution, elements, positions)
    return float(np.max(np.abs(stress)))


def dataset(grid: pd.DataFrame) -> pd.DataFrame:
    peaks = [
        fem_peak(length, ratio, ELEMENTS)
        for length, ratio in grid[base.FEATURES].itertuples(index=False, name=None)
    ]
    data = grid.assign(peak_pa=peaks, root_pa=root_stress(grid.length_m))
    return data.assign(factor=data.peak_pa / data.root_pa)


def check_mesh(grid: pd.DataFrame) -> None:
    length = grid.length_m.max()
    ratios = grid.height_ratio.unique()
    exact = root_stress(length) * reference_factor(ratios)
    worst = []
    for elements in (ELEMENTS // 2, ELEMENTS):
        peaks = np.array([fem_peak(length, r, elements) for r in ratios])
        error = np.max(np.abs(peaks / exact - 1))
        print(f"{elements} elements, worst relative peak stress error {error:.6g}")
        worst.append(error)
    if not worst[1] < worst[0] < 1e-4:
        raise ValueError("Expected mesh refinement to reduce the maximum stress error")


def _piecewise_basis(data: pd.DataFrame) -> np.ndarray:
    return np.maximum(np.log(THRESHOLD / data.height_ratio), 0.0) ** 2


def fit_piecewise(train: pd.DataFrame) -> float:
    """Fit curvature for a continuous log-quadratic with a flat clamp branch."""
    x = _piecewise_basis(train)
    if not (x > 0).any():
        raise ValueError("Fitting curvature requires a training ratio below 0.5")
    return float((x @ positive_log(train[["factor"]])["factor"]) / (x @ x))


def predict_piecewise(test: pd.DataFrame, coefficient: float) -> pd.Series:
    """Predict peak stress in Pa from a fitted piecewise curvature coefficient."""
    return test.root_pa * np.exp(coefficient * _piecewise_basis(test))


def piecewise(train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    """Fit a continuous log-quadratic with a flat clamp branch and zero join slope."""
    return predict_piecewise(test, fit_piecewise(train))


def evaluate(data: pd.DataFrame, epochs: int = 200) -> pd.DataFrame:
    """Predict stress in Pa, then retain signed errors for each test beam and seed."""
    train = data[data.split == "training"]
    valid = data[data.split == "validation"]
    test = data[data.split == "test"]
    predictions = {"Piecewise": piecewise(train, test)}
    for name, features, target in (
        ("Direct", base.FEATURES, "peak_pa"),
        ("Scaled", ["height_ratio"], "factor"),
    ):
        columns = [*features, target]
        training = positive_log(train[columns])
        validation = positive_log(valid[columns])
        inputs = positive_log(test[features])
        for seed in SEEDS:
            torch.manual_seed(seed)
            fit = nn.fit(
                nn.NeuralNetwork(len(features), 1, (32, 32, 32)),
                training,
                validation,
                epochs=epochs,
                batch_size=128,
                learning_rate=0.001,
                feature_columns=features,
                target_columns=[target],
            )
            values = np.exp(nn.predict(inputs, fit)[target])
            predictions[f"{name} {seed}"] = (
                values * test.root_pa if target == "factor" else values
            )
    errors = pd.DataFrame(predictions).sub(test.peak_pa, axis=0)
    if not np.isfinite(errors.to_numpy()).all():
        raise ValueError("Invalid test predictions")
    return errors.set_index([test.height_ratio, test.length_m]).sort_index()


def summarize(errors: pd.DataFrame) -> pd.DataFrame:
    """Compute MAE for each seed before combining runs."""
    r = errors.index.get_level_values("height_ratio")
    inside = r >= TRAIN_MIN
    groups = {
        "Interpolation": inside,
        "Interior peak (in range)": inside & (r < THRESHOLD),
        "Threshold": r == THRESHOLD,
        "Clamp peak above threshold": r > THRESHOLD,
        "Extrapolation": ~inside,
    }
    return pd.DataFrame(
        {name: errors.loc[mask].abs().mean() / 1e6 for name, mask in groups.items()}
    ).T


def plot_errors(errors: pd.DataFrame) -> None:
    """Show the direction of peak stress errors at each held-out taper ratio."""
    from experiments.plotting import COLORS, plt, save, setup

    setup()
    signed = errors.groupby(level="height_ratio").mean() / 1e6
    fig = plt.figure(figsize=(10.5, 7.4), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    overview = fig.add_subplot(grid[0, :])
    outside = fig.add_subplot(grid[1, 0])
    detail = fig.add_subplot(grid[1, 1])
    fig.suptitle(f"Peak stress error at {len(signed)} unseen taper ratios")
    overview.set(title="Interpolation (r = 0.25 to 1.00)", xlim=(TRAIN_MIN, 1.0))
    outside.set(title="Extrapolation (r < 0.25)", xlim=(0.144, 0.252))
    detail.set(title="Zoom near transition (r = 0.49 to 0.51)", xlim=(0.485, 0.515))
    for ax, values in (
        (overview, signed.loc[TRAIN_MIN:]),
        (outside, signed.loc[signed.index < TRAIN_MIN]),
        (detail, signed.loc[0.49:0.51]),
    ):
        ax.axhline(0, color="0.45", lw=1, zorder=1)
        ax.set_ylabel("Signed error vs. FEM (MPa)")
        if ax is not outside:
            ax.axvline(THRESHOLD, color="0.4", ls="--", lw=1.1, zorder=1)
        if ax is not overview:
            ax.set_xlabel("Tip-to-root height ratio, r")
        dodge = 0.00045 if ax is detail else 0.0
        for name, label, color, marker, offset in (
            ("Direct", "A · Direct NN", COLORS[2], "o", -dodge),
            ("Scaled", "B · Scaled NN", COLORS[3], "D", dodge),
        ):
            runs = values[[f"{name} {seed}" for seed in SEEDS]]
            ax.errorbar(
                values.index + offset,
                runs.mean(axis=1),
                yerr=runs.std(axis=1),
                fmt=marker,
                ms=5,
                color=color,
                capsize=3,
                elinewidth=1.4,
                label=label,
                zorder=3,
            )
        ax.plot(
            values.index,
            values.Piecewise,
            "--",
            color="#008fe0",
            lw=1.5,
            label="C · Piecewise regression",
            zorder=2,
        )
    overview.set_ylim(-0.064, 0.020)
    overview.text(
        THRESHOLD - 0.01,
        0.0165,
        "← interior peak",
        ha="right",
        va="center",
        fontsize=9.5,
        color="0.3",
    )
    overview.text(
        THRESHOLD + 0.01,
        0.0165,
        "clamp peak →",
        ha="left",
        va="center",
        fontsize=9.5,
        color="0.3",
    )
    overview.set_xticks([0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    outside.set_xticks([0.15, 0.17, 0.19, 0.21, 0.23, 0.25])
    detail.set_xticks([0.49, 0.50, 0.51])
    handles, labels = overview.get_legend_handles_labels()
    order = [1, 2, 0]
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="outside lower center",
        ncol=3,
        fontsize=10,
        title=f"Network means ± 1 SD across {len(SEEDS)} seeds",
        title_fontsize=10,
    )
    save(fig, __file__, "peak_stress_errors")


def main() -> None:
    torch.set_num_threads(1)
    grid = designs()
    check_mesh(grid)
    data = dataset(grid)
    errors = evaluate(data)
    scores = summarize(errors)
    print("Peak stress MAE (MPa)")
    print(scores.to_string())
    print(scores.T.groupby(scores.columns.str.split().str[0]).mean().T.to_string())
    test = data.loc[data.split == "test"].set_index(["height_ratio", "length_m"])
    factors = errors.add(test.peak_pa, axis=0).div(test.root_pa, axis=0)
    print("Predicted peak / clamp stress averaged across lengths")
    print(factors.groupby(level="height_ratio").mean().to_string())
    print("Signed errors averaged across lengths (MPa)")
    print((errors.groupby(level="height_ratio").mean() / 1e6).to_string())
    plot_errors(errors)


if __name__ == "__main__":
    main()
