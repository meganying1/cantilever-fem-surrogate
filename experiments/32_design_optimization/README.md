# Can trained surrogates select the lightest feasible tapered cantilever?

## Prediction

Ranking models by feasibility first and mass closeness to the FEM optimum
second, I expect:

- **Deflection (in range): C → B → A**, following
  [Experiment 29](../29_taper_curvature/README.md) (quadratic regression beat
  the scaled network on unseen tapers) and
  [Experiment 27](../27_taper_generalization/README.md) (scaled network beat
  direct network).
- **Stress (in range): B → A → C**, following
  [Experiment 31](../31_taper_stress/README.md), where B had the lowest
  interpolation MAE while C underpredicted peak stress between
  $r \approx 0.31$ and $0.43$ (risking unsafe picks).
- **Stress (extrapolation): C → A → B**, following Experiment 31's
  extrapolation signs, where C overpredicted peak stress (conservative) while
  both networks underpredicted it, with A closer to zero than B.

## Problem setup and models

For a 20 mm wide aluminum cantilever ($E=70$ GPa, $\rho=2700\text{ kg/m}^3$)
with 20 mm root height under a 10 N downward tip load, beam mass is
$m(L,r)=\rho b h_{\text{root}} L (1+r)/2$. Given a required span $L$ and
allowable limits $(\delta_{\text{allow}}, \sigma_{\text{allow}})$, select
the lightest candidate $r \in [0.15, 1.0]$ predicted to satisfy
$\delta_{\max} \le \delta_{\text{allow}}$ and
$\sigma_{\max} \le \sigma_{\text{allow}}$, then verify the chosen beam with
FEM.

| Model | Deflection surrogate | Stress surrogate |
| --- | --- | --- |
| A · Direct NN | $\ln L, \ln r \to \ln \delta_{\max}$ | $\ln L, \ln r \to \ln |\sigma|_{\max}$ |
| B · Scaled NN | $\ln r \to \ln(\delta_{\max}/\delta_{\text{uniform}})$ | $\ln r \to \ln(|\sigma|_{\max}/S)$ |
| C · Regression | Quadratic $\ln r$ fit to $\delta_{\max}/\delta_{\text{uniform}}$ | Piecewise log-quadratic fit to $|\sigma|_{\max}/S$ |

A matches the original length-and-taper network from
[Experiment 26](../26_fem_surrogate/README.md), and B matches the taper-only
(length-scaled) network from
[Experiment 27](../27_taper_generalization/README.md).

## Method

Train on the same 560 beams ($r \in [0.25, 1.0]$, 28 lengths in
0.30–0.69 m) and 152 validation beams as
[Experiment 31](../31_taper_stress/README.md), using 128 cubic Hermite
elements so one FEM solve provides both tip deflection and peak stress.
Screen 250 evenly spaced candidate taper ratios in $[0.15, 1.0]$ at four
unseen lengths (0.35, 0.45, 0.55 and 0.65 m; 1,000 candidates total).

Construct 36 design specifications (12 per regime, three target boundaries
at each test length):

- **Deflection (in range):** active deflection limits targeting
  $r \in \{0.35, 0.55, 0.75\}$.
- **Stress (in range):** active stress limits targeting
  $r \in \{0.28, 0.34, 0.42\}$.
- **Stress (extrapolation):** active stress limits targeting
  $r \in \{0.17, 0.20, 0.23\}$, below the training minimum of 0.25.

Networks use three 32-unit ReLU layers, training-only standardization,
AdamW, learning rate 0.001, batch size 128, and 200 epochs averaged across
seeds 0, 1 and 2. Every selected design is verified against FEM for true
feasibility, constraint violation above the limit, signed mass difference vs.
the FEM optimum, and candidate false-accept / false-reject rates.

## Design selection results (FEM-verified)

| Regime | Model | Feasible (%) | Mean viol. (%) | Max viol. (%) | Mass diff (%) | False accept (%) | False reject (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Deflection (in range) | A · Direct NN | 72.2 | 0.234 | 1.524 | −0.003 | 0.50 | 0.46 |
| Deflection (in range) | B · Scaled NN | **100.0** | **0.000** | **0.000** | +0.174 | **0.00** | 0.71 |
| Deflection (in range) | C · Regression | **100.0** | **0.000** | **0.000** | **+0.065** | **0.00** | 0.45 |
| Stress (in range) | A · Direct NN | 88.9 | 0.046 | 0.314 | +0.123 | 0.25 | 0.35 |
| Stress (in range) | B · Scaled NN | **100.0** | **0.000** | **0.000** | **+0.145** | **0.00** | 0.27 |
| Stress (in range) | C · Regression | 33.3 | 0.573 | 0.995 | −0.410 | 2.46 | 0.00 |
| Stress (extrapolation) | A · Direct NN | 27.8 | 3.685 | 10.916 | −0.657 | 29.49 | 0.01 |
| Stress (extrapolation) | B · Scaled NN | 0.0 | 12.916 | 21.675 | −2.309 | 69.95 | 0.00 |
| Stress (extrapolation) | C · Regression | **100.0** | **0.000** | **0.000** | **+1.432** | **0.00** | 2.11 |

![Constraint violations and mass differences across design regimes](../../figures/32_design_optimization/design_selection.png)

**All three regime rankings match my prediction.** On deflection in range
(**C → B → A**), both C and B achieve 100% feasibility, with C closer to the
minimum FEM mass (+0.065% vs. +0.174% for B), while A drops to 72.2%
feasibility. A has near-zero mean mass error on deflection (−0.003%) only
because unsafe lighter picks and safe heavier picks cancel—highlighting why
feasibility must be evaluated before mass.

On in-range stress (**B → A → C**), **B (Scaled NN)** is the only model with
100% feasibility across both in-range regimes (+0.145% mass penalty). A
reaches 88.9% feasibility (max 0.31% violation), while C drops to 33.3%
feasibility (max 1.00% violation) because its one-parameter piecewise curve
underpredicts peak stress between $r \approx 0.31$ and $0.43$.

**In extrapolation, the safety ranking flips completely.** Because both
networks underpredict peak stress below $r=0.25$, B violates the stress
limit on every single extrapolation spec (mean violation 12.9%, max 21.7%,
70.0% of infeasible candidates falsely accepted) and A violates 72.2% of
specs (max 10.9%). C overpredicts stress below 0.25, so it achieves 100%
feasibility at a +1.43% mass penalty. Independent FEM verification catches
every unsafe pick before commitment.

## Computational efficiency

| Stage | Wall-clock time (s) |
| --- | ---: |
| FEM training/validation labels (712 beams) | 6.00 |
| Direct FEM screening (1,000 candidates) | 8.41 |
| FEM verification (36 selected beams) | 0.30 |
| A · Direct NN fit / screen 1,000 candidates | 1.57 / 0.0019 |
| B · Scaled NN fit / screen 1,000 candidates | 1.40 / 0.0019 |
| C · Regression fit / screen 1,000 candidates | 0.0017 / 0.0016 |

Once trained, all three surrogates screen 1,000 candidates in ~2 ms—over
4,400× faster than direct 1D FEM (8.41 s, ~8.4 ms/beam). Including the 6.0 s
upfront FEM labeling cost (and ~1.4–1.6 s network training), screening pays
off above roughly 715 candidate evaluations for regression and ~900 for a
neural network on this 1D solver. For 2D/3D FEM where each solve takes
seconds to minutes, that break-even point drops dramatically, while keeping
a final FEM verification step essentially free.

## Reproduce

From the repository root with the solver and learning dependencies installed:

```sh
python -m experiments.32_design_optimization.experiment
```
