"""Can trained surrogates select the lightest feasible tapered cantilever?"""

from importlib import import_module
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from beam_design import fem
from beam_design.ml import neural_network as nn
from beam_design.ml import regression
from beam_design.ml.preprocessing import positive_log

base = import_module("experiments.26_fem_surrogate.experiment")
stress_exp = import_module("experiments.31_taper_stress.experiment")

DENSITY_KG_M3 = 2700.0
ELEMENTS = stress_exp.ELEMENTS
SEEDS = (0, 1, 2)
TEST_LENGTHS = (0.35, 0.45, 0.55, 0.65)
CANDIDATE_COUNT = 250
REGIMES = (
    "Deflection (in range)",
    "Stress (in range)",
    "Stress (extrapolation)",
)


def beam_mass_g(length, ratio):
    """Beam mass in grams for the fixed 20 mm x 20 mm aluminum root section."""
    volume_m3 = base.ROOT.width * base.ROOT.height * length * (1 + ratio) / 2
    return 1000.0 * DENSITY_KG_M3 * volume_m3


def uniform_tip_deflection(length):
    """Exact Euler-Bernoulli tip deflection in meters for a uniform (r=1) beam."""
    return (
        abs(base.LOAD.force_n)
        * length**3
        / (3 * base.MATERIAL.youngs_modulus * base.ROOT.inertia)
    )


def fem_response(
    length: float, ratio: float, elements: int = ELEMENTS
) -> tuple[float, float]:
    """Return (tip_deflection_m, peak_stress_pa) from a single FEM solve."""
    beam = base.make_beam(length, ratio)
    solution = fem.solve_cantilever(beam, base.MATERIAL, base.LOAD, elements)
    tip_m = fem.tip_displacement(beam, solution, elements)
    positions = np.linspace(0, length, 8 * elements + 1)
    stress = fem.stress_profile(beam, base.MATERIAL, solution, elements, positions)
    peak_pa = float(np.max(np.abs(stress)))
    return tip_m, peak_pa


def evaluate_grid(grid: pd.DataFrame, elements: int = ELEMENTS) -> pd.DataFrame:
    """Attach FEM tip deflection, peak stress, scaling references, and mass."""
    responses = [
        fem_response(length, ratio, elements)
        for length, ratio in grid[base.FEATURES].itertuples(index=False, name=None)
    ]
    tip_m, peak_pa = zip(*responses, strict=True)
    data = grid.assign(
        tip_m=np.asarray(tip_m, dtype=float),
        peak_pa=np.asarray(peak_pa, dtype=float),
        tip_ref=uniform_tip_deflection(grid.length_m),
        root_pa=stress_exp.root_stress(grid.length_m),
        mass_g=beam_mass_g(grid.length_m, grid.height_ratio),
    )
    return data.assign(
        tip_factor=data.tip_m / data.tip_ref,
        factor=data.peak_pa / data.root_pa,
    )


def training_grid() -> pd.DataFrame:
    """Reuse Experiment 31's training and validation grids (r in [0.25, 1.0])."""
    grid = stress_exp.designs()
    return grid[grid.split.isin(["training", "validation"])].reset_index(drop=True)


def candidate_grid() -> pd.DataFrame:
    """Dense candidate taper ratios spanning extrapolation and interpolation."""
    ratios = np.linspace(0.15, 1.0, CANDIDATE_COUNT)
    lengths = pd.DataFrame({"length_m": TEST_LENGTHS})
    return lengths.merge(pd.DataFrame({"height_ratio": ratios}), how="cross")


def design_specs(candidates: pd.DataFrame) -> pd.DataFrame:
    """Build 36 single-active-constraint specs across three regimes."""
    rows = []
    # Targets pick known active boundaries so each regime tests a distinct failure mode.
    regime_targets = (
        ("Deflection (in range)", (0.35, 0.55, 0.75), "deflection"),
        ("Stress (in range)", (0.28, 0.34, 0.42), "stress"),
        ("Stress (extrapolation)", (0.17, 0.20, 0.23), "stress"),
    )
    for regime, targets, active in regime_targets:
        for length in TEST_LENGTHS:
            subset = candidates[candidates.length_m == length]
            for target_r in targets:
                idx = (subset.height_ratio - target_r).abs().idxmin()
                ref = subset.loc[idx]
                if active == "deflection":
                    delta_allow = float(ref.tip_m)
                    sigma_allow = float(10.0 * ref.root_pa)
                else:
                    delta_allow = float(10.0 * ref.tip_ref)
                    sigma_allow = float(ref.peak_pa)
                rows.append(
                    {
                        "regime": regime,
                        "length_m": length,
                        "target_r": float(ref.height_ratio),
                        "delta_allow_m": delta_allow,
                        "sigma_allow_pa": sigma_allow,
                    }
                )
    return pd.DataFrame(rows)


def _fit_nn(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    features: list[str],
    target: str,
    seed: int,
    epochs: int,
):
    columns = [*features, target]
    torch.manual_seed(seed)
    return nn.fit(
        nn.NeuralNetwork(len(features), 1, (32, 32, 32)),
        positive_log(train[columns]),
        positive_log(valid[columns]),
        epochs=epochs,
        batch_size=128,
        learning_rate=0.001,
        feature_columns=features,
        target_columns=[target],
    )


def fit_and_predict(
    train_data: pd.DataFrame,
    candidates: pd.DataFrame,
    *,
    epochs: int = 200,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, float]]]:
    """Fit all surrogate families and predict (tip_m, peak_pa) on candidates."""
    train = train_data[train_data.split == "training"]
    valid = train_data[train_data.split == "validation"]
    predictions: dict[str, pd.DataFrame] = {}
    timings: dict[str, dict[str, float]] = {}

    # C · Regression: quadratic log-taper deflection + piecewise log-quadratic stress.
    t0 = perf_counter()
    tip_reg = regression.fit(
        train,
        feature_columns=["height_ratio"],
        target_columns=["tip_factor"],
        interaction_terms=[("height_ratio", "height_ratio")],
    )
    stress_coef = stress_exp.fit_piecewise(train)
    fit_c = perf_counter() - t0

    t0 = perf_counter()
    tip_c = (
        regression.predict(candidates[["height_ratio"]], tip_reg)["tip_factor"]
        * candidates.tip_ref
    )
    stress_c = stress_exp.predict_piecewise(candidates, stress_coef)
    screen_c = perf_counter() - t0
    predictions["Regression"] = pd.DataFrame(
        {"tip_m": tip_c, "peak_pa": stress_c}, index=candidates.index
    )
    timings["Regression"] = {"fit_s": fit_c, "screen_s": screen_c}

    # A · Direct NN and B · Scaled NN across 3 seeds.
    for family, features, tip_target, stress_target, scaled in (
        ("Direct", base.FEATURES, "tip_m", "peak_pa", False),
        ("Scaled", ["height_ratio"], "tip_factor", "factor", True),
    ):
        inputs = positive_log(candidates[features])
        fit_times = []
        screen_times = []
        for seed in SEEDS:
            t0 = perf_counter()
            tip_net = _fit_nn(train, valid, features, tip_target, seed, epochs)
            stress_net = _fit_nn(train, valid, features, stress_target, seed, epochs)
            fit_times.append(perf_counter() - t0)

            t0 = perf_counter()
            tip_pred = np.exp(nn.predict(inputs, tip_net)[tip_target])
            stress_pred = np.exp(nn.predict(inputs, stress_net)[stress_target])
            if scaled:
                tip_pred = tip_pred * candidates.tip_ref
                stress_pred = stress_pred * candidates.root_pa
            screen_times.append(perf_counter() - t0)
            predictions[f"{family} {seed}"] = pd.DataFrame(
                {"tip_m": tip_pred, "peak_pa": stress_pred}, index=candidates.index
            )
        timings[family] = {
            "fit_s": float(np.mean(fit_times)),
            "screen_s": float(np.mean(screen_times)),
        }

    return predictions, timings


def select_designs(
    specs: pd.DataFrame,
    candidates: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Pick the lightest predicted-feasible beam per spec and verify with FEM."""
    rows = []
    for spec_id, spec in specs.iterrows():
        mask = candidates.length_m == spec.length_m
        pool = candidates.loc[mask]
        true_ok = (pool.tip_m <= spec.delta_allow_m) & (
            pool.peak_pa <= spec.sigma_allow_pa
        )
        if not true_ok.any():
            raise ValueError(f"Spec {spec_id} has no FEM-feasible candidate")
        opt = pool.loc[pool.loc[true_ok, "mass_g"].idxmin()]

        for model, pred in predictions.items():
            sub = pred.loc[mask]
            pred_ok = (sub.tip_m <= spec.delta_allow_m) & (
                sub.peak_pa <= spec.sigma_allow_pa
            )

            n_infeasible = int((~true_ok).sum())
            n_feasible = int(true_ok.sum())
            false_accept_pct = (
                100.0 * float((pred_ok & ~true_ok).sum()) / n_infeasible
                if n_infeasible
                else 0.0
            )
            false_reject_pct = (
                100.0 * float((~pred_ok & true_ok).sum()) / n_feasible
                if n_feasible
                else 0.0
            )

            if pred_ok.any():
                chosen = pool.loc[pool.loc[pred_ok, "mass_g"].idxmin()]
                found = True
                delta_viol = max(0.0, float(chosen.tip_m / spec.delta_allow_m - 1.0))
                sigma_viol = max(0.0, float(chosen.peak_pa / spec.sigma_allow_pa - 1.0))
                violation_pct = 100.0 * max(delta_viol, sigma_viol)
                feasible = violation_pct == 0.0
                mass_diff_pct = 100.0 * float(chosen.mass_g / opt.mass_g - 1.0)
                chosen_r = float(chosen.height_ratio)
            else:
                found = False
                violation_pct = np.nan
                feasible = False
                mass_diff_pct = np.nan
                chosen_r = np.nan

            rows.append(
                {
                    "spec_id": spec_id,
                    "regime": spec.regime,
                    "length_m": spec.length_m,
                    "model": model,
                    "family": model.split()[0],
                    "opt_r": float(opt.height_ratio),
                    "chosen_r": chosen_r,
                    "found": found,
                    "feasible": feasible,
                    "violation_pct": violation_pct,
                    "mass_diff_pct": mass_diff_pct,
                    "false_accept_pct": false_accept_pct,
                    "false_reject_pct": false_reject_pct,
                }
            )
    return pd.DataFrame(rows)


def summarize(selections: pd.DataFrame) -> pd.DataFrame:
    """Aggregate design-selection metrics per regime and model family."""
    per_run = (
        selections.groupby(["regime", "family", "model"], sort=False)
        .agg(
            feasible_pct=("feasible", lambda s: 100.0 * s.mean()),
            mean_viol_pct=("violation_pct", "mean"),
            max_viol_pct=("violation_pct", "max"),
            mean_mass_diff_pct=("mass_diff_pct", "mean"),
            abs_mass_diff_pct=("mass_diff_pct", lambda s: s.abs().mean()),
            false_accept_pct=("false_accept_pct", "mean"),
            false_reject_pct=("false_reject_pct", "mean"),
        )
        .reset_index()
    )
    return (
        per_run.groupby(["regime", "family"], sort=False)
        .mean(numeric_only=True)
        .reindex(
            pd.MultiIndex.from_product(
                [REGIMES, ("Direct", "Scaled", "Regression")],
                names=["regime", "family"],
            )
        )
    )


def plot_results(selections: pd.DataFrame) -> None:
    """Show constraint violations and mass impact across regimes for each surrogate."""
    from experiments.plotting import COLORS, plt, save, setup

    setup()
    per_run = (
        selections.groupby(["regime", "family", "model"], sort=False)
        .agg(
            mean_viol_pct=("violation_pct", "mean"),
            max_viol_pct=("violation_pct", "max"),
            mean_mass_diff_pct=("mass_diff_pct", "mean"),
        )
        .reset_index()
    )

    fig, (ax_viol, ax_mass) = plt.subplots(
        1, 2, figsize=(10.5, 4.7), layout="constrained"
    )
    fig.suptitle("Surrogate-assisted minimum-mass design (36 specs, FEM-verified)")

    x = np.arange(len(REGIMES))
    width = 0.25
    families = (
        ("Direct", "A · Direct NN", COLORS[2]),
        ("Scaled", "B · Scaled NN", COLORS[3]),
        ("Regression", "C · Regression", "#008fe0"),
    )
    short_labels = [
        "Deflection\n(in range)",
        "Stress\n(in range)",
        "Stress\n(extrapolation)",
    ]

    for i, (family, label, color) in enumerate(families):
        offset = (i - 1) * width
        sub = per_run[per_run.family == family]
        viol_means, viol_stds = [], []
        mass_means, mass_stds = [], []
        for regime in REGIMES:
            g = sub[sub.regime == regime]
            viol_means.append(float(g.mean_viol_pct.mean()))
            viol_stds.append(float(g.mean_viol_pct.std(ddof=1)) if len(g) > 1 else 0.0)
            mass_means.append(float(g.mean_mass_diff_pct.mean()))
            mass_stds.append(
                float(g.mean_mass_diff_pct.std(ddof=1)) if len(g) > 1 else 0.0
            )

        ax_viol.bar(
            x + offset,
            viol_means,
            width,
            yerr=viol_stds if family != "Regression" else None,
            capsize=3,
            color=color,
            label=label,
            zorder=3,
        )
        ax_mass.bar(
            x + offset,
            mass_means,
            width,
            yerr=mass_stds if family != "Regression" else None,
            capsize=3,
            color=color,
            label=label,
            zorder=3,
        )

    ax_viol.set(
        title="Mean constraint violation",
        ylabel="FEM violation above limit (%)",
        xticks=x,
        xticklabels=short_labels,
    )
    ax_viol.axhline(0, color="0.45", lw=1, zorder=1)

    ax_mass.set(
        title="Signed mass difference vs. FEM optimum",
        ylabel="Selected mass vs. FEM optimum (%)",
        xticks=x,
        xticklabels=short_labels,
    )
    ax_mass.axhline(0, color="0.45", lw=1, zorder=1)
    ax_mass.text(
        0.03,
        0.95,
        "Above 0: safe, heavier",
        transform=ax_mass.transAxes,
        va="top",
        ha="left",
        fontsize=9.5,
        color="0.3",
    )
    ax_mass.text(
        0.03,
        0.05,
        "Below 0: lighter, infeasible",
        transform=ax_mass.transAxes,
        va="bottom",
        ha="left",
        fontsize=9.5,
        color="0.3",
    )

    handles, labels = ax_viol.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=3,
        fontsize=10,
        title=f"Network bars show mean ± 1 SD across {len(SEEDS)} seeds",
        title_fontsize=10,
    )
    save(fig, __file__, "design_selection")


def main() -> None:
    torch.set_num_threads(1)

    t0 = perf_counter()
    train_data = evaluate_grid(training_grid())
    data_gen_s = perf_counter() - t0

    t0 = perf_counter()
    candidates = evaluate_grid(candidate_grid())
    fem_screen_s = perf_counter() - t0

    specs = design_specs(candidates)
    predictions, timings = fit_and_predict(train_data, candidates)
    selections = select_designs(specs, candidates, predictions)

    t0 = perf_counter()
    for row in selections[selections.model == "Regression"].itertuples():
        if row.found:
            fem_response(row.length_m, row.chosen_r)
    verify_s = perf_counter() - t0

    summary = summarize(selections)
    print("Design selection summary by regime and model")
    print(summary.to_string(float_format=lambda v: f"{v:.3f}"))

    print("\nWall-clock timings (seconds)")
    timing_rows = [
        {
            "stage": f"FEM training/val labels ({len(train_data)} beams)",
            "seconds": data_gen_s,
        },
        {
            "stage": f"Direct FEM screening ({len(candidates)} candidates)",
            "seconds": fem_screen_s,
        },
        {
            "stage": f"FEM verification ({len(specs)} selected beams)",
            "seconds": verify_s,
        },
    ]
    for family in ("Direct", "Scaled", "Regression"):
        timing_rows.append(
            {
                "stage": f"{family} fit (both targets)",
                "seconds": timings[family]["fit_s"],
            }
        )
        timing_rows.append(
            {
                "stage": f"{family} screen ({len(candidates)} candidates)",
                "seconds": timings[family]["screen_s"],
            }
        )
    print(
        pd.DataFrame(timing_rows).to_string(
            index=False, float_format=lambda v: f"{v:.4f}"
        )
    )

    plot_results(selections)


if __name__ == "__main__":
    main()
