# Cantilever beams from finite elements to machine learning

**How well can a surrogate predict deflection and peak stress when a beam's
geometry or loading changes?**

The first 11 experiments compare Euler–Bernoulli beam theory with a cubic
Hermite finite element solver. Experiments 12–18 use analytical labels to
test regression and neural networks on uniform, tip-loaded cantilevers.
Experiments 19–21 compare tip and distributed loads at equal total force.
The longer-term goal is to select the lightest feasible beam and check that
the surrogate's choice satisfies the design limits.

## Why train on FEM results when an analytical solution is available?

In Experiment 26, we can still calculate tip deflection by integrating the
beam equation along the taper. That gives us an independent way to check
the finite element solver before using its predictions as training targets.
Only the surrogate learns from the data. The FEM solver stays fixed.

This lets us test a workflow we could later use for complex geometries
where analytical solutions are impractical and repeated simulations are
expensive. Here, test error measures how closely the surrogate reproduces
FEM deflections. We haven't established whether training and using a
surrogate saves time for these beams.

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

![Peak stress location across the taper threshold](figures/09_taper_peak_threshold/peak_location_vs_taper.png)

![Network errors by length interval and depth](figures/18_length_generalization/length_errors.png)

## Setup

Use Python 3.12 or later. From the repository root on macOS or Linux, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[solver,data,experiments,dev]"
```

This covers Experiments 01–15, 19 and 22, plotting and the core tests. For Experiments
16–18, 20–21, 23–25 and the neural network tests, also install the learning dependencies.

```sh
python -m pip install -e ".[learning]"
```

## Datasets

Run each command separately. Each writes a full CSV and training, validation
and test CSVs under `data/`. Generated data stay local.

| Command | Cases | Rows | Used by |
| --- | --- | ---: | --- |
| `python -m beam_design.dataset` | Rectangles under tip loads | 1,000 | 12–13, 16–18 |
| `python -m beam_design.dataset --sections` | Nine section families under tip loads | 9,000 | 14–15, 22 |
| `python -m beam_design.dataset --loads` | Rectangles under both tip and uniform loads | 2,000 | 19–21 |

The generators split beam designs 70/20/10. The paired dataset keeps both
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
The datasets require $L/h \ge 10$ and $\delta/L \le 0.1$. They report
downward tip deflection in meters and peak bending stress magnitude in pascals.
These filters do not check yielding.

## Experiments

After [setup](#setup), generate the relevant [dataset](#datasets) and run
an experiment from the repository root. For example, to check transfer
across section families, run

```sh
python -m beam_design.dataset --sections
python -m experiments.15_section_generalization.experiment
python -m experiments.15_section_generalization.plot
```

Each linked README gives the prediction, method, commands and results.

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

</details>

[19_load_regression](experiments/19_load_regression/README.md) compares raw and
log-linear regression with and without a load indicator. Both models learned
which load produced the larger response. Only the log-linear model recovered
the correct change in magnitude across all validation beams.

[20_load_network](experiments/20_load_network/README.md) compares one shared
network with separate networks for each load at the same depth. With equal
updates per network, sharing increased mean uniform-load errors at all four
depths. Tip-load results depended on the target and depth.

[21_early_stopping](experiments/21_early_stopping/README.md) compares patience
settings on the same ten training histories. Patience 20 would save 42.75%
of epochs with mean validation MSE 0.84% above the full-run minimum averaged
across seeds.

[22_section_features](experiments/22_section_features/README.md) compares
section properties, dimensions alone and dimensions with a shape indicator
for solid rectangles and circles.

[23_wall_thickness](experiments/23_wall_thickness/README.md) compares six models
on hollow rectangles. It generates five wall thicknesses per design in memory
and keeps each design in one split.

[24_log_transforms](experiments/24_log_transforms/README.md) holds the five
inputs fixed, including section properties I and c, and compares four ways
to apply logarithms to neural network inputs and targets.

[25_feature_representation](experiments/25_feature_representation/README.md)
compares dimensions with section properties before and after logging neural
network inputs and targets.

## Project structure

- [beam_design](beam_design/) contains section geometry, loads and solvers.
- [beam_design/dataset](beam_design/dataset/) contains shared sampling rules, rectangle and section generators, paired loads and the dataset CLI.
- [beam_design/ml](beam_design/ml/) contains regression, neural networks, error metrics and feature coverage checks.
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
