# Tip deflection at matched second moment of area

Will rectangular, solid circular, and hollow circular cantilevers deflect by
the same amount when their bending stiffness is equal?

## Method

Use a 300 mm cantilever with Young's modulus of 70 GPa and a downward 10 N
point load at the tip. Start with a 100 × 10 mm rectangle and calculate the
solid circle diameter using `d = (64 * I / π) ** 0.25`, where
`I = b * h**3 / 12` is the rectangle's second moment of area about its bending
axis. For the hollow circle, set the ratio `r` of inner to outer diameter to
0.80. The hollow section has `I = π * (d_outer**4 - d_inner**4) / 64`, so the
matching outer diameter is `d_outer = d / (1 - r**4) ** 0.25`. Use the
unrounded diameters in the solve. Compare a one-element cubic Hermite FEM
solution with the closed-form result for each uniform beam.

Follow the [setup instructions](../../README.md#experiments)
and run this command from the project root.

```sh
python -m experiments.02_matched_inertia_fem.experiment
```

## Prediction and results

In linear Euler–Bernoulli bending, the tip deflection for this load is
`F * L**3 / (3 * E * I)`. With load, span, modulus, and second moment of area
held fixed, all three beams should deflect by the same amount.

| Section | Dimensions (mm) | I (m⁴) | FEM tip (mm) | Closed-form tip (mm) |
| --- | --- | ---: | ---: | ---: |
| Rectangle | 100 × 10 | 8.333333333e−9 | 0.154286 | 0.154286 |
| Solid circle | ⌀20.298419 | 8.333333333e−9 | 0.154286 | 0.154286 |
| Hollow circle | ⌀23.156644 outer, ⌀18.525316 inner | 8.333333333e−9 | 0.154286 | 0.154286 |

All deflections are downward. The largest difference between FEM results is
`1.4e-16 mm`, and the largest relative difference from the closed-form tip
deflection is `2.0e-15`. Both are consistent with floating-point rounding.

## Surrogate follow-up

Train on rectangular beams and hold solid and hollow circular beams out for
testing. Compare a model using section dimensions with one using `I` as the
section input. Use matched sections to check whether each model preserves the
same tip-deflection prediction when the section shape changes.
