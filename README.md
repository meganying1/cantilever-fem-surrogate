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

## Uniform beam experiment

From the project root, install the experiment dependencies and run the comparison.

```sh
python -m pip install -e ".[experiments]"
python -m experiments.01_uniform_beam_analytical.experiment
```

The
[experiment notes](experiments/01_uniform_beam_analytical/README.md) compare three rectangular
cantilevers under the same tip load.

## Matched cross-section experiment

Compare tip deflection for rectangular, solid circular, and hollow circular
cantilevers with the same second moment of area, span, material, and tip force.

```sh
python -m pip install -e ".[experiments,solver]"
python -m experiments.02_matched_inertia_fem.experiment
```

See the [experiment notes](experiments/02_matched_inertia_fem/README.md) for the prediction,
results, and proposed surrogate comparison.

## Uniform beam FEM experiment

Repeat the uniform beam comparison with the finite element solver.

```sh
python -m pip install -e ".[experiments,solver]"
python -m experiments.03_uniform_beam_fem.experiment
```

The [experiment notes](experiments/03_uniform_beam_fem/README.md) compare the
FEM results with the closed-form values.

## Project structure

- `beam_design/` contains the Python package.
- `tests/` is for unit tests.
- `experiments/` and `notebooks/` are for experiments and exploratory analysis.
- `docs/` and `figures/` are for methods and results.

## Tests

The [workflow](.github/workflows/tests.yml) checks Python syntax and runs the test suite on pushes and pull requests. To run the same tests locally, install the solver dependencies in the active environment.

```sh
python -m pip install -e ".[solver]"
python -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
