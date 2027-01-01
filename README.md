# Cantilever beams from finite elements to machine learning

**How well can a surrogate predict deflection and peak stress when a beam's
geometry or loading changes?**

I use cantilever beams to test how much mechanics a regression model or
neural network needs to learn. For tapered beams, supplying the known
cubic dependence on length cut the network's mean absolute error (MAE)
by 97% on longer, tip-loaded beams with unseen tapers. In a follow-up
with two load types, a six-coefficient regression fit a separate quadratic
curve in log space for each load. It achieved lower deflection MAE than
all three network runs.

[Setup](#setup) · [Experiment index](#experiments)

| Experiments | What changes |
| --- | --- |
| 01–11 | Check finite element predictions against beam theory as geometry, taper, loading and mesh resolution change. |
| 12–18 | Train regression models and neural networks on analytical deflection and stress labels. Test transfer to new sections and longer beams. |
| 19–21 | Compare tip and distributed loads at equal total force, then test network sharing and early stopping. |
| 22–25 | Vary the geometry inputs, wall thickness information and log transformations. |
| 26–30 | Train on FEM tip deflections; test known length scaling, load-specific taper relationships and extrapolation outside the training taper range. |
| 31 | Predict peak bending stress as the maximum moves away from the clamp. |
| 32 | Select the lightest feasible beam under deflection and stress limits, verify picks with FEM, and compare timing. |

In [Experiment 32](experiments/32_design_optimization/README.md), the
surrogates select the lightest feasible beam under deflection and stress
limits and verify each choice with FEM: the length-scaled network stays
100% feasible in range (within +0.18% of minimum mass), while regression
remains the only safe model in stress extrapolation (+1.43% mass penalty)
and screening 1,000 candidates runs over 4,400× faster than direct FEM.

## How FEM and machine learning connect

In Experiments 26–30, a cubic Hermite finite element model (FEM) generates
the downward tip deflections used for training. Only the surrogate learns
from the data. I check the solver at the longest beam length by refining
the mesh and independently integrating the beam equation. Both methods
assume linear elastic Euler–Bernoulli bending, so agreement checks numerical
accuracy under those assumptions. Physical validation would require measurements.

[Experiment 26](experiments/26_fem_surrogate/README.md) trains models to
predict deflection directly. Starting in Experiment 27, we can supply the
known length dependence and ask the model to learn a dimensionless factor.

$$
g(r,t)=\frac{\delta_{\mathrm{FEM}} E I_{\mathrm{root}}}{F L^3},
\qquad
\hat\delta=\frac{F L^3}{E I_{\mathrm{root}}}\hat g(r,t)
$$

The rectangular section has constant width and a height that varies
linearly along the beam. Here $r$ is the tip-to-root height ratio,
$t$ is 0 for a tip load and 1 for a uniform load along the span,
$F$ is total force, $L$ is length, $E$ is Young's modulus and
$I_{\mathrm{root}}$ is the root section's second moment of area.
Experiment 27 uses tip loads only. Experiments 28–30 add uniform loading
and test how the learned taper relationship changes with load type.

This workflow could extend to geometries where repeated simulations are
expensive. We haven't measured whether a surrogate saves time for these beams.

## Key findings

- **Taper can move peak stress away from the clamp.** For a linearly tapered
  rectangular beam under a tip load, the peak moves inward when
  $r_b + 2r_h < 2$, where the ratios are tip width and height divided by
  their respective root dimensions. [Experiment 09](experiments/09_taper_peak_threshold/README.md)
  tested 25 cases across the boundary.
- **The choice of inputs explains transfer across shapes.** A log-linear
  model trained on 700 rectangles reproduced analytical labels to numerical
  precision on 1,600 validation beams from eight other section families.
  All nine families share the same response equations in length, inertia,
  extreme fiber distance, force and Young's modulus. Raw regression averaged
  5.67 mm of deflection error and 32.17 MPa of stress error on the same beams.
  [Experiment 15](experiments/15_section_generalization/README.md) examines
  which inputs fell outside the training data.
- **The most accurate depth changed with length.** In
  [Experiment 18](experiments/18_length_generalization/README.md), four hidden
  layers gave the lowest mean neural network errors in the two shortest
  intervals and three layers in the three longest. Each point averages three
  runs. The accepted beam populations also change with length.
- **Log transforms changed which geometry inputs worked best.** For hollow
  rectangles in [Experiment 25](experiments/25_feature_representation/README.md),
  dimensions gave lower mean validation errors for both targets with raw
  inputs and targets. After taking logs of both, section properties gave lower
  mean errors across three network seeds.
- **Supplying the cubic length law improved extrapolation.** On longer
  beams at unseen taper ratios in [Experiment 27](experiments/27_taper_generalization/README.md),
  mean network MAE fell from 0.077116 to 0.001999 mm
  when the network learned only the taper factor. The two log-linear fits tied to
  numerical precision because the original already recovered cubic scaling.
- **Load type changes how deflection responds to taper.** Allowing separate
  taper slopes in log space reduced MAE by 77% for tip loads and 68% for
  distributed loads compared with a single shared slope in
  [Experiment 28](experiments/28_taper_loads/README.md). The network still
  had lower MAE.
- **A different curvature for each load changed the ranking.** In
  [Experiment 29](experiments/29_taper_curvature/README.md), the quadratic
  regression with separate curvatures had the lowest MAE for both loads
  in both length ranges. On longer beams under tip loading, MAE was
  0.000106 mm versus 0.001598 mm for the network averaged over three seeds.
  Experiments 27–29 reuse the same 19 midpoints between training ratios.
  The longer beams extend beyond the training lengths. The new taper
  ratios test interpolation within the training range.

- **Extrapolating the taper factor changed the model ranking.** In
  [Experiment 30](experiments/30_taper_extrapolation/README.md), training on
  ratios from 0.4 to 0.8 and holding test lengths fixed across taper regions
  left separate curvatures with the lowest MAE in every group. Outside
  the training ratios, the linear interaction also beat the mean network.

![Tip deflection errors for quadratic regression and the neural network](figures/29_taper_curvature/curvature_errors.png)

At a height ratio of 0.625, the shared quadratic fit (orange) overpredicts
tip-load deflection by 0.152% and underpredicts distributed-load deflection
by 0.154%. The blue curves allow separate curvatures. The lower panels
magnify their signed errors 30 times vertically. Purple diamonds show the
network mean and bars show one sample standard deviation across three seeds.

## Setup

Use Python 3.12 or later. From the repository root on macOS or Linux,
install the full environment and run Experiment 30. It generates its own
FEM data, checks the mesh, fits the models and saves the figures.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[solver,data,experiments,learning,dev]"
python -m experiments.30_taper_extrapolation.experiment
```

For Experiments 01–15, 19 and 22 or the core tests alone, omit
`learning` from the install command and skip the final command.

## Datasets

Experiments 01–11 and 23–32 need no generated CSVs. Experiments 23–25
generate hollow rectangles in memory. Experiments 26–32 build their own
length and taper grids and solve for FEM labels during each run.

For Experiments 12–22, run the relevant command below. Each writes a full
CSV and training, validation and test CSVs under `data/`. Generated data
stay local.

| Command | Cases | Rows | Used by |
| --- | --- | ---: | --- |
| `python -m beam_design.dataset` | Rectangles under tip loads | 1,000 | 12–13, 16–18 |
| `python -m beam_design.dataset --sections` | Nine section families under tip loads | 9,000 | 14–15, 22 |
| `python -m beam_design.dataset --loads` | Rectangles under both tip and uniform loads | 2,000 | 19–21 |

The CSV generators split beam designs 70/20/10. The paired dataset keeps both
observations of each beam together. A tip load (`is_distributed=0`) and a
full-span uniform load (`is_distributed=1`) share the same total force
$F$ in newtons. The uniform intensity is $F/L$ in N/m. Use the saved splits
to compare directly with the original rectangular dataset.

For models fitted to paired data, select the physical inputs with
`feature_columns=FEATURE_COLUMNS` or include the load type with
`feature_columns=[*FEATURE_COLUMNS, "is_distributed"]`. For log-linear
regression, also pass `categorical_columns=["is_distributed"]` when using
the indicator so its zero and one values stay unchanged.

The models assume linear elasticity, small deflections and slender beams.
The CSV datasets require $L/h \ge 10$ and $\delta/L \le 0.1$. They report
downward tip deflection in meters and peak bending stress magnitude in pascals.
These filters do not check yielding.

## Experiments

After [setup](#setup), run experiments from the repository root.
For a study that uses saved [datasets](#datasets), generate the splits
first. For example, to check transfer across section families, run

```sh
python -m beam_design.dataset --sections
python -m experiments.15_section_generalization.experiment
python -m experiments.15_section_generalization.plot
```

Open a group to find each study’s methods, commands and results.

<details>
<summary>01–05 · Uniform beams and solver verification</summary>

| Folder | Question |
| --- | --- |
| [`01_uniform_beam_analytical`](experiments/01_uniform_beam_analytical/README.md) | Can a longer rectangular cantilever match a shorter one's tip deflection? |
| [`02_matched_inertia_fem`](experiments/02_matched_inertia_fem/README.md) | Do rectangular and circular sections with the same I deflect the same? |
| [`03_uniform_beam_fem`](experiments/03_uniform_beam_fem/README.md) | Does FEM reproduce the analytical results of experiment 01? |
| [`04_cross_section_fem_check`](experiments/04_cross_section_fem_check/README.md) | Does FEM match the analytical results for every cross-section type? |
| [`05_equal_area_sections`](experiments/05_equal_area_sections/README.md) | Which section shape is stiffest and strongest for the same area? |

</details>

<details>
<summary>06–09 · Taper and peak stress</summary>

| Folder | Question |
| --- | --- |
| [`06_tapered_beam`](experiments/06_tapered_beam/README.md) | How does tapering change deflection and where stress peaks? |
| [`07_near_uniform_taper`](experiments/07_near_uniform_taper/README.md) | Do tapered-beam results approach uniform-beam ones as the taper vanishes? |
| [`08_single_direction_taper`](experiments/08_single_direction_taper/README.md) | Does peak stress stay at the root when only width or only height tapers? |
| [`09_taper_peak_threshold`](experiments/09_taper_peak_threshold/README.md) | At what taper ratios does peak stress leave the root? |

![Peak stress location across the taper threshold](figures/09_taper_peak_threshold/peak_location_vs_taper.png)

</details>

<details>
<summary>10–11 · Distributed loading and FEM error</summary>

| Folder | Question |
| --- | --- |
| [`10_distributed_load`](experiments/10_distributed_load/README.md) | How do moment, stress and deflection change under a distributed load? |
| [`11_distributed_load_fem_error`](experiments/11_distributed_load_fem_error/README.md) | Where and how fast does FEM stress converge under a distributed load? |

</details>

<details>
<summary>12–15 · Regression and section transfer</summary>

| Folder | Question |
| --- | --- |
| [`12_log_linear_regression`](experiments/12_log_linear_regression/README.md) | Can regression recover the beam equations from the training data? |
| [`13_raw_linear_regression`](experiments/13_raw_linear_regression/README.md) | How much do log transforms improve the linear baseline? |
| [`14_multi_section_regression`](experiments/14_multi_section_regression/README.md) | Can one model describe all nine cross-sections? |
| [`15_section_generalization`](experiments/15_section_generalization/README.md) | Does a model trained on rectangles transfer to other sections? |

</details>

<details>
<summary>16–18 · Neural networks and longer beams</summary>

| Folder | Question |
| --- | --- |
| [`16_small_neural_network`](experiments/16_small_neural_network/README.md) | How does a one-layer network compare with regression on matched longer beams? |
| [`17_network_depth`](experiments/17_network_depth/README.md) | Does adding hidden layers improve accuracy at fixed width? |
| [`18_length_generalization`](experiments/18_length_generalization/README.md) | How does error change on independently sampled beams up to 2 m long? |

![Network errors by length interval and depth](figures/18_length_generalization/length_errors.png)

</details>

<details>
<summary>19–21 · Load type and network training</summary>

| Folder | Question |
| --- | --- |
| [`19_load_regression`](experiments/19_load_regression/README.md) | Can a load indicator recover the change in response at equal total force? |
| [`20_load_network`](experiments/20_load_network/README.md) | Does a shared network outperform separate networks for the two load types? |
| [`21_early_stopping`](experiments/21_early_stopping/README.md) | How many epochs could early stopping save, and how would validation error change? |

The log-linear model recovered the change in response magnitude across
all validation beams. For networks trained with equal updates per network,
sharing increased mean uniform-load errors at all four depths. On ten
training histories, patience 20 would have saved 42.75% of epochs with
mean validation MSE 0.84% above the full-run minimum averaged across seeds.

</details>

<details>
<summary>22–25 · Geometry inputs and log transformations</summary>

| Folder | Question |
| --- | --- |
| [`22_section_features`](experiments/22_section_features/README.md) | Can dimensions and a shape indicator replace section properties? |
| [`23_wall_thickness`](experiments/23_wall_thickness/README.md) | Can a network compensate for missing wall thickness? |
| [`24_log_transforms`](experiments/24_log_transforms/README.md) | Which combinations of logged inputs and targets help a network learn the effect of wall thickness? |
| [`25_feature_representation`](experiments/25_feature_representation/README.md) | Does logging change whether dimensions or section properties give lower error? |

</details>

<details>
<summary>26–32 · FEM surrogates for tapered beams</summary>

| Folder | Question |
| --- | --- |
| [`26_fem_surrogate`](experiments/26_fem_surrogate/README.md) | How well do models trained on FEM deflections extrapolate to longer beams? |
| [`27_taper_generalization`](experiments/27_taper_generalization/README.md) | Does enforcing cubic length scaling improve predictions at unseen taper ratios? |
| [`28_taper_loads`](experiments/28_taper_loads/README.md) | Does a load-by-taper interaction improve predictions for tip and distributed loads? |
| [`29_taper_curvature`](experiments/29_taper_curvature/README.md) | Can separate quadratic taper curves for each load type outperform the network? |
| [`30_taper_extrapolation`](experiments/30_taper_extrapolation/README.md) | How well do the models extrapolate beyond the range of training taper ratios? |
| [`31_taper_stress`](experiments/31_taper_stress/README.md) | Does scaling by clamp stress help predict peak stress inside and below the training taper range? |
| [`32_design_optimization`](experiments/32_design_optimization/README.md) | Can trained surrogates select the lightest feasible beam under deflection and stress limits? |

</details>

## Project structure

- [beam_design](beam_design/) contains section geometry, loads and solvers.
- [beam_design/dataset](beam_design/dataset/) contains shared sampling rules, rectangle and section generators, paired loads and the dataset CLI.
- [beam_design/ml](beam_design/ml/) contains raw and log-linear regression with interaction terms, neural networks, error metrics and feature coverage checks.
- [experiments](experiments/) contains the numbered studies and shared plotting settings.
- [figures](figures/) contains the generated plots referenced by the experiments.

## Tests

The [workflow](.github/workflows/tests.yml) runs the core suite and a separate
CPU PyTorch suite. After installing the dependencies above, run

```sh
ruff check .
ruff format --check .
ty check beam_design experiments tests
python -m unittest discover -s tests -v
python -m unittest discover -s tests/learning -v
```

The type checker cannot resolve relative imports inside numbered experiment
folders. Those imports are checked by Python when the modules load.

## License

[MIT](LICENSE)
