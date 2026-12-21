# Raw linear regression on uniform cantilevers

How does fitting a linear model in physical units affect validation accuracy
for tip deflection and peak stress?

## Prediction

I expect raw linear regression to have much higher validation error for tip
deflection and higher error for peak stress. Deflection scales with the cube
of length, so equal increases in length give different increases in deflection.
For peak stress, doubling the length doubles the stress increase from adding
the same force. A raw linear model uses a single slope for each input.

## Method

Fit both models on the same 700 uniform rectangular cantilevers with tip
loads. Compare their errors on the same 200 validation beams and reserve the
test split. Both models use length, second moment of area, extreme fiber
offset, force, and Young's modulus.

The raw model fits the targets in physical units. Its inputs are standardized
using training statistics for numerical conditioning during least squares.
The fitted coefficients are converted back to physical input units before
prediction. Standardizing this way preserves the affine model form.

After generating the splits with `python -m beam_design.dataset`, run from
the repository root.

```sh
python -m experiments.13_raw_linear_regression.experiment
```

## Results

| Target | Model | Validation MAE | Maximum absolute error | Maximum relative error | Negative predictions |
| --- | --- | ---: | ---: | ---: | ---: |
| Tip deflection | Raw linear | 4.882 mm | 35.39 mm | 3.777e3 | 40/200 (20%) |
| Tip deflection | Log-linear | 6.837e−13 mm | 7.994e−12 mm | 1.520e−13 | 0/200 (0%) |
| Peak stress | Raw linear | 16.58 MPa | 352.3 MPa | 2.251e2 | 27/200 (13.5%) |
| Peak stress | Log-linear | 5.729e−13 MPa | 1.359e−11 MPa | 3.991e−14 | 0/200 (0%) |

Relative errors are dimensionless ratios, not percentages. Both targets are
positive magnitudes, so negative predictions are physically invalid.

### Validation predictions

![Raw and log-linear validation predictions against analytical responses](../../figures/13_raw_linear_regression/model_parity.png)

Each point represents a validation beam. The dashed line marks perfect
prediction, and the shaded area marks negative predictions. The raw model
tends to underestimate larger responses and can predict negative magnitudes
for small responses. Log-linear predictions coincide with the equality line
to plotting precision.

### Dependence on the inputs

![Predicted responses as length, inertia or modulus varies](../../figures/13_raw_linear_regression/feature_sweeps.png)

Each column varies one input while holding the others fixed. The baseline is
a 0.5 m beam, 20 mm wide and 12 mm high, with a 10 N tip load and a Young's
modulus of 70 GPa. Inertia is varied by changing width at fixed height, so
the extreme fiber offset remains constant. Each row uses a common vertical
scale for comparison.

- **Length:** The analytical deflection grows cubically with length, while
  the raw model predicts a straight line. Stress is linear in length for
  these fixed inputs, but the raw model learns a different slope and offset.
- **Inertia:** Both analytical responses decrease in proportion to 1/I.
  The raw model cannot reproduce this curvature.
- **Young's modulus:** Deflection is inversely proportional to E, while
  peak stress is independent of E for a cantilever with a prescribed tip
  load. The raw model incorrectly predicts a dependence of stress on E.

These controlled sweeps illustrate the learned model behavior; the validation
errors above come from the separate 200-beam validation split.

### Interpretation

The results support the prediction. Taking logs turns the governing power
laws into relationships that linear regression can represent exactly.
The raw model instead uses one constant slope per input, even when the
true response depends on products or ratios of several inputs. All beams
in this comparison follow the same uniform-beam analytical equations, so
the near-zero log-linear errors do not establish accuracy for other loading
conditions or beam types.

Regenerate both figures from the repository root with
`python -m experiments.13_raw_linear_regression.plot`.
