# Recovering the cantilever equations with log-linear regression

Can a model learn the exponents for tip deflection and peak stress from
uniform rectangular beams under a tip load?

## Method

From the repository root, install the dependencies and generate the split
CSVs if needed. The last command runs the experiment.

```sh
python -m pip install -e ".[solver,data,experiments]"
python -m beam_design.dataset
python -m experiments.12_log_linear_regression.experiment
```

Take natural logs of the five positive inputs and two positive targets in SI
units. Keep the log values unstandardized so each fitted weight can be read
directly as a power-law exponent. A column of ones supplies the intercept.

NumPy least squares fits a 6 × 2 coefficient matrix on 700 training rows.
Exponentiate the predictions for 200 validation rows to measure errors in
meters and pascals. Reserve the 100 test rows for final evaluation.

## Prediction

The tip deflection is `F L³ / (3 E I)` and the peak stress is `F L c / I`.
Taking logs turns the powers into coefficients and the factor 1/3 into
an intercept of ln(1/3).

I expect log-linear regression to recover the theoretical exponents and
intercepts to floating-point precision.

## Results

| Coefficient | Deflection (theoretical) | Deflection (learned) | Stress (theoretical) | Stress (learned) |
| --- | ---: | ---: | ---: | ---: |
| Length, L | 3 | 3 | 1 | 1 |
| Second moment of area, I | −1 | −1 | −1 | −1 |
| Extreme fiber offset, c | 0 | 0 | 1 | 1 |
| Force, F | 1 | 1 | 1 | 1 |
| Young's modulus, E | −1 | −1 | 0 | 0 |
| Intercept | −1.098612 | −1.098612 | 0 | 0 |

Coefficients are rounded to six decimal places. The maximum absolute exponent
errors are 3.11e−15 for tip deflection and 5.77e−15 for peak stress.
The absolute intercept errors are 6.66e−16 and 3.80e−15, respectively.

| Target | Validation MAE | Maximum relative validation error |
| --- | ---: | ---: |
| Tip deflection | 6.837e−16 m | 1.520e−13 |
| Peak stress | 5.729e−7 Pa | 3.991e−14 |

The fitted coefficients match the predicted exponents and intercepts to
floating-point precision. The validation beams follow the same equations as
the training beams. This establishes a baseline for comparing other models on
uniform tip-loaded beams.
