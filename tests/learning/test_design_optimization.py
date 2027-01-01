import unittest
from importlib import import_module

import numpy as np
import pandas as pd

experiment = import_module("experiments.32_design_optimization.experiment")


class DesignOptimizationTests(unittest.TestCase):
    def test_beam_mass_and_uniform_deflection(self):
        self.assertAlmostEqual(experiment.beam_mass_g(0.5, 1.0), 540.0)
        self.assertAlmostEqual(experiment.beam_mass_g(0.5, 0.5), 405.0)
        tip_fem, peak_fem = experiment.fem_response(0.5, 1.0, elements=32)
        self.assertAlmostEqual(
            tip_fem / experiment.uniform_tip_deflection(0.5), 1.0, delta=1e-5
        )
        self.assertAlmostEqual(
            peak_fem / experiment.stress_exp.root_stress(0.5), 1.0, delta=1e-5
        )

    def test_design_specs_cover_three_regimes(self):
        ratios = np.linspace(0.15, 1.0, 25)
        grid = pd.DataFrame({"length_m": experiment.TEST_LENGTHS}).merge(
            pd.DataFrame({"height_ratio": ratios}), how="cross"
        )
        candidates = experiment.evaluate_grid(grid, elements=16)
        specs = experiment.design_specs(candidates)
        self.assertEqual(len(specs), 36)
        self.assertEqual(
            specs.groupby("regime").size().to_dict(),
            dict.fromkeys(experiment.REGIMES, 12),
        )

    def test_select_designs_captures_error_asymmetry(self):
        ratios = np.linspace(0.15, 1.0, 40)
        grid = pd.DataFrame({"length_m": [0.5]}).merge(
            pd.DataFrame({"height_ratio": ratios}), how="cross"
        )
        candidates = experiment.evaluate_grid(grid, elements=16)
        ref = candidates.iloc[(candidates.height_ratio - 0.30).abs().argmin()]
        specs = pd.DataFrame(
            [
                {
                    "regime": "Stress (in range)",
                    "length_m": 0.5,
                    "target_r": float(ref.height_ratio),
                    "delta_allow_m": float(10.0 * ref.tip_ref),
                    "sigma_allow_pa": float(ref.peak_pa),
                }
            ]
        )
        predictions = {
            "Exact": candidates[["tip_m", "peak_pa"]].copy(),
            "Over": candidates[["tip_m", "peak_pa"]].assign(
                peak_pa=candidates.peak_pa * 1.05
            ),
            "Under": candidates[["tip_m", "peak_pa"]].assign(
                peak_pa=candidates.peak_pa * 0.95
            ),
        }
        selected = experiment.select_designs(specs, candidates, predictions).set_index(
            "model"
        )

        self.assertTrue(selected.loc["Exact", "feasible"])
        self.assertEqual(selected.loc["Exact", "violation_pct"], 0.0)
        self.assertEqual(selected.loc["Exact", "mass_diff_pct"], 0.0)

        self.assertTrue(selected.loc["Over", "feasible"])
        self.assertEqual(selected.loc["Over", "violation_pct"], 0.0)
        self.assertGreater(selected.loc["Over", "mass_diff_pct"], 0.0)
        self.assertEqual(selected.loc["Over", "false_accept_pct"], 0.0)
        self.assertGreater(selected.loc["Over", "false_reject_pct"], 0.0)

        self.assertFalse(selected.loc["Under", "feasible"])
        self.assertGreater(selected.loc["Under", "violation_pct"], 0.0)
        self.assertLess(selected.loc["Under", "mass_diff_pct"], 0.0)
        self.assertGreater(selected.loc["Under", "false_accept_pct"], 0.0)

    def test_summarize_structure_and_aggregation(self):
        models = ("Direct 0", "Direct 1", "Scaled 0", "Scaled 1", "Regression")
        rows = []
        for regime in experiment.REGIMES:
            for model in models:
                # Give Direct 0 and Direct 1 different values to verify seed averaging
                # and absolute mass difference aggregation.
                is_d0 = model == "Direct 0"
                is_d1 = model == "Direct 1"
                rows.append(
                    {
                        "spec_id": 0,
                        "regime": regime,
                        "length_m": 0.5,
                        "model": model,
                        "family": model.split()[0],
                        "opt_r": 0.3,
                        "chosen_r": 0.3,
                        "found": True,
                        "feasible": not is_d0,
                        "violation_pct": 4.0 if is_d0 else 0.0,
                        "mass_diff_pct": -2.0 if is_d0 else (6.0 if is_d1 else 0.0),
                        "false_accept_pct": 10.0 if is_d0 else 0.0,
                        "false_reject_pct": 0.0,
                    }
                )
        summary = experiment.summarize(pd.DataFrame(rows))
        self.assertEqual(summary.shape, (9, 7))
        self.assertEqual(
            list(summary.index.get_level_values("regime").unique()),
            list(experiment.REGIMES),
        )
        direct = summary.loc[(experiment.REGIMES[0], "Direct")]
        self.assertAlmostEqual(direct["feasible_pct"], 50.0)
        self.assertAlmostEqual(direct["mean_viol_pct"], 2.0)
        self.assertAlmostEqual(direct["max_viol_pct"], 4.0)
        self.assertAlmostEqual(direct["abs_mass_diff_pct"], 4.0)
        self.assertAlmostEqual(direct["false_accept_pct"], 5.0)
