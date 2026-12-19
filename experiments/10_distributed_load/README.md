# Distributed load on a uniform beam

How do bending moment, stress and tip deflection change when the same total
load is spread along the span instead of applied at the tip?

## Method

Follow the [setup instructions](../../README.md#experiments) and run this
command from the project root.

```sh
python -m experiments.10_distributed_load.experiment
```

A 300 mm cantilever with a 20 × 40 mm rectangular section and E = 70 GPa
carries either a 10 N tip force F or a distributed load w = F / L = 33.3 N/m
with the same total. Moment and stress are compared analytically at
x / L = 0, 0.25, 0.5 and 0.75. Tip deflection is compared analytically and with
FEM on 16 elements.

## Prediction

With t = x / L, statics gives

- tip load: M = F (L − x) = F L (1 − t)
- distributed load: M = w (L − x)² / 2 = F L (1 − t)² / 2, since the load
  beyond x, w (L − x), acts at its midpoint.

The ratio is (1 − t) / 2: one half at the wall, where the distributed load's
resultant acts at L / 2 instead of L, falling to zero at the tip. The section
is the same, so stress M y / I follows the same ratio.

Tip deflection is F L³ / (3 E I) for the tip load and w L⁴ / (8 E I) =
F L³ / (8 E I) for the distributed load, a ratio of 3/8. Load near the wall
acts on a short lever arm, so it bends the tip less.

## Results

| x / L | Tip-load M (N·m) | Distributed M (N·m) | (1 − t) / 2 | M ratio | Stress ratio |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3.00 | 1.500 | 0.500 | 0.500 | 0.500 |
| 0.25 | 2.25 | 0.844 | 0.375 | 0.375 | 0.375 |
| 0.5 | 1.50 | 0.375 | 0.250 | 0.250 | 0.250 |
| 0.75 | 0.75 | 0.094 | 0.125 | 0.125 | 0.125 |

| Method | Tip-load tip (µm) | Distributed tip (µm) | Ratio |
| --- | ---: | ---: | ---: |
| Analytical | 12.0536 | 4.5201 | 0.375000 |
| FEM, 16 elements | 12.0536 | 4.5201 | 0.375000 |

- Moment and stress ratios match (1 − t) / 2 to 1e-16.
- The tip deflection ratio is 3/8 exactly analytically and to 1e-13 with FEM.
  FEM nodal deflections stay exact under a distributed load, even though the
  exact deflection is quartic and the elements are cubic. FEM stress does not;
  [experiment 11](../11_distributed_load_fem_error/README.md) looks at that
  error.
