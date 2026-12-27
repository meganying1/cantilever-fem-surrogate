# Can dimensions and a shape indicator replace section properties?

## Prediction

I expect adding a circle indicator to help the model match the physics-based
model because it may learn which relationships between width, height, stress
and deflection apply to each section type.

## Run from the repository root

```sh
python -m beam_design.dataset --sections
python -m experiments.22_section_features.experiment
```

## Comparison

All three log-linear regressions use length, tip force and Young’s modulus.
Only the section inputs change.

| Model | Section inputs |
| --- | --- |
| Section properties | Second moment of area I and extreme-fiber distance c |
| Dimensions | Bounding width b and height h |
| Dimensions + shape | b, h and an unlogged indicator (rectangle 0, circle 1) |

For circles, both dimensions equal the diameter. The experiment constructs
these columns on copies of the existing splits. Each model fits both targets
by least squares in log space and returns predictions in SI units.

Use the same uniform, linear elastic Euler–Bernoulli beams and downward tip
loads as [Experiment 14](../14_multi_section_regression/README.md). With
sampling seed 0 and split seeds 42 (rectangles) and 43 (circles), each shape
contributes 700 training and 200 validation beams. The 100 test beams per
shape remain unused. Targets are downward tip displacement and peak bending
stress magnitude at the clamp.

## Validation results

Mean absolute errors are computed after converting predictions back to
physical units. The table converts meters to mm and Pa to MPa.

| Model | Rectangle MAE (mm) | Circle MAE (mm) | Rectangle MAE (MPa) | Circle MAE (MPa) |
| --- | ---: | ---: | ---: | ---: |
| Section properties | 3.47e-14 | 4.28e-14 | 1.12e-13 | 1.87e-13 |
| Dimensions | 1.345 | 1.370 | 5.522 | 8.374 |
| Dimensions + shape | 2.44e-14 | 2.24e-14 | 7.09e-14 | 1.04e-13 |

Adding the indicator matched the section-property model to numerical
precision. Both had maximum relative errors below 2.1e-14 across both
targets. Dimensions alone gave overall MAEs of 1.358 mm and 6.948 MPa.

## Why one indicator works

Compare a square of side d with a circle of diameter d. Their bounding
dimensions and extreme-fiber distances are identical, yet their second
moments of area differ. With the same length, load and material, both
responses scale inversely with I.

$$
\frac{\delta_{circle}}{\delta_{square}}
=\frac{\sigma_{circle}}{\sigma_{square}}
=\frac{d^4/12}{\pi d^4/64}=\frac{16}{3\pi}\approx1.698.
$$

Dimensions alone give these beams identical inputs. The indicator lets the
model add the log of that ratio to both log predictions.

| Fitted term in dimensions + shape | Log deflection | Log peak stress |
| --- | ---: | ---: |
| log width | −1 | −1 |
| log height | −3 | −2 |
| Circle indicator | 0.529247 | 0.529247 |

The prediction was supported, with one refinement. The fitted slopes are
shared. For a circle, substituting b = h = d combines the exponents into
−4 for deflection and −3 for stress. Only the constant multiplier changes,
so no shape-by-dimension interactions are needed.

Both shapes appear in training. This comparison does not establish transfer
to an unseen shape. For a hollow section, varying wall thickness can change
both targets while leaving the outer dimensions and shape indicator fixed.
