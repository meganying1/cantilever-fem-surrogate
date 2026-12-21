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

| Target | Raw linear validation MAE | Log-linear validation MAE |
| --- | ---: | ---: |
| Tip deflection | 4.882 mm | 6.837e−13 mm |
| Peak stress | 16.58 MPa | 5.729e−13 MPa |

The raw model had higher validation error for both targets. Here, taking
logs turns the governing power laws into relationships that linear regression
can represent. All beams in this comparison follow the same uniform-beam
equations.
