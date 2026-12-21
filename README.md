# Scientific ML for tapered beams

**Can a surrogate pick the lightest beam that meets a deflection limit?**

A low average prediction error can still hide a poor choice near a design limit. This study will compare finite elements, direct integration and learned estimates on the same geometries.

## Setup

Use Python 3.12 or later. From the repository root on macOS or Linux, create a virtual environment once and activate it.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
```

Optional dependencies are listed in [pyproject.toml](pyproject.toml). Install them with `python -m pip install -e ".[solver,learning]"` as needed.

## Experiments

Install the experiment and solver dependencies once, then run any experiment
from the project root as a module.

```sh
python -m pip install -e ".[experiments,solver]"
python -m experiments.<folder>.experiment
```

| Folder | Question |
| --- | --- |
| [`01_uniform_beam_analytical`](experiments/01_uniform_beam_analytical/README.md) | Can a longer rectangular cantilever match a shorter one's tip deflection? |
| [`02_matched_inertia_fem`](experiments/02_matched_inertia_fem/README.md) | Do rectangular and circular sections with the same I deflect the same? |
| [`03_uniform_beam_fem`](experiments/03_uniform_beam_fem/README.md) | Does FEM reproduce the analytical results of experiment 01? |
| [`04_cross_section_fem_check`](experiments/04_cross_section_fem_check/README.md) | Does FEM match the analytical results for every cross-section type? |
| [`05_equal_area_sections`](experiments/05_equal_area_sections/README.md) | Which section shape is stiffest and strongest for the same area? |
| [`06_tapered_beam`](experiments/06_tapered_beam/README.md) | How does tapering change deflection and where stress peaks? |
| [`07_near_uniform_taper`](experiments/07_near_uniform_taper/README.md) | Do tapered-beam results approach uniform-beam ones as the taper vanishes? |
| [`08_single_direction_taper`](experiments/08_single_direction_taper/README.md) | Does peak stress stay at the root when only width or only height tapers? |
| [`09_taper_peak_threshold`](experiments/09_taper_peak_threshold/README.md) | At what taper ratios does peak stress leave the root? |
| [`10_distributed_load`](experiments/10_distributed_load/README.md) | How do moment, stress and deflection change under a distributed load? |
| [`11_distributed_load_fem_error`](experiments/11_distributed_load_fem_error/README.md) | Where and how fast does FEM stress converge under a distributed load? |
| [`12_log_linear_regression`](experiments/12_log_linear_regression/README.md) | Can regression recover the beam equations from the training data? |
| [`13_raw_linear_regression`](experiments/13_raw_linear_regression/README.md) | How much do log transforms improve the linear baseline? |

Each folder's README covers the method, prediction and results.

## Project structure

- `beam_design/` contains the Python package.
- `beam_design/ml/` contains log-linear regression and per-target error metrics.
- `tests/` is for unit tests.
- `experiments/` and `notebooks/` are for experiments and exploratory analysis.
- `docs/` and `figures/` are for methods and results.

## Tests

The [workflow](.github/workflows/tests.yml) checks Python syntax, runs Ruff lint and format checks, and runs the test suite on pushes and pull requests. To run the same checks locally, install the solver and dev dependencies in the active environment.

```sh
python -m pip install -e ".[solver,dev]"
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
