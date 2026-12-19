# Uniform beam comparison with finite elements

Does the finite element solver reproduce the closed-form tip deflection and
root stress from the [uniform beam experiment](../01_uniform_beam_analytical/README.md)?

## Method

Follow the [setup instructions](../../README.md#uniform-beam-fem-experiment)
and run this command from the project root.

```sh
python -m experiments.03_uniform_beam_fem.experiment
```

Use the same three designs, load, width, and Young's modulus as experiment 01.
Solve each cantilever with one cubic Hermite element. Read the tip deflection
from the tip displacement DOF. Compute the top-fiber root stress
`E * u″(0) * (h / 2)` with `beam_design.fem.bending_stress`, which evaluates
the curvature `u″` of the Hermite solution at the clamp.

## Prediction

The closed-form deflection under a tip load is a cubic in x. Cubic Hermite
elements contain this shape exactly, so FEM should match the closed-form
values to floating-point precision.

## Results

| Design | Length (mm) | Height (mm) | FEM tip (mm) | FEM root stress (MPa) | Volume (cm³) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 300 | 10 | 0.154286 | 1.80 | 300 |
| A | 360 | 10 | 0.266606 | 2.16 | 360 |
| B | 360 | 12 | 0.154286 | 1.50 | 432 |

The largest relative difference from the closed-form tip deflection and root
stress is `2.0e-15`, consistent with floating-point rounding.
