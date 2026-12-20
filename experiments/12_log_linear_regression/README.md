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

## Prediction and results

The tip deflection is `F L³ / (3 E I)` and the peak stress is `F L c / I`.
Taking logs turns the powers into coefficients and the factor 1/3 into
an intercept of ln(1/3).

| Target | Fitted weights in order L, I, c, F, E | Intercept | Maximum relative validation error |
| --- | --- | ---: | ---: |
| Tip deflection | 3, −1, 0, 1, −1 | −1.098612 | 1.52e−13 |
| Peak stress | 1, −1, 1, 1, 0 | 0 | 3.99e−14 |

The fitted coefficients match the predicted exponents to six decimal places.
The validation beams follow the same equations as the training beams. This
establishes a baseline for comparing other models on uniform tip-loaded beams.
