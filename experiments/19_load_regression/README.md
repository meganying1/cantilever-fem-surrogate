# Can regression learn the effect of load distribution?

Can a single binary input distinguish a tip force from the same total force
spread uniformly along a rectangular cantilever? Check both the predicted
responses and the change in response for each beam.

## Prediction

I expect log-linear regression to do well with the load indicator. I expect
raw linear regression to do less well.

## Method

Use the same 1,000 uniform solid rectangles as Experiment 13. Split by beam
before pairing the loads (sampling seed 0, split seed 42). For each beam,
hold length $L$, inertia $I$, extreme fiber distance $c$, total downward
force $F$ and Young's modulus $E$ fixed. Set $t$ (`is_distributed`) to 0
for a tip load and 1 for a full-span uniform load of intensity $F/L$ in N/m.
The force input is in newtons in both cases.

The analytical Euler–Bernoulli labels assume slender, linearly elastic beams
with small deflections. Downward deflection is positive. The stress target
is the peak bending stress magnitude, which occurs at the clamp in both cases.

| Split | Designs | Observations | Use |
| --- | ---: | ---: | --- |
| Training | 700 | 1,400 | Fit all four models |
| Validation | 200 | 400 | Compare on the same pairs |
| Test | 100 | 200 | Reserved |

Both loads cover exactly the same five-dimensional physical inputs. Of the
200 validation designs, 108 lie inside the training convex hull in both raw
and log coordinates. All 200 count toward the reported errors. The experiment
tests new beams under two known load types.

Fit least squares with the five physical features, then repeat with $t$.
The raw model standardizes features for the solve and restores the coefficients
to physical units. The log-linear model takes natural logs of the continuous
inputs and targets, leaves $t$ unchanged and exponentiates predictions.

From the project root with the [core dependencies](../../README.md#setup),
run

```sh
python -m beam_design.dataset --loads
python -m experiments.19_load_regression.experiment
```

## Validation results

Each cell gives **deflection MAE in mm / stress MAE in MPa**. The combined
MAE weights the two loads equally because each beam appears once per load.

| Model | Indicator | Tip | Uniform | Combined |
| --- | --- | ---: | ---: | ---: |
| Raw | No | 4.214 / 14.249 | 3.070 / 11.794 | 3.642 / 13.022 |
| Raw | Yes | 4.713 / 15.995 | 2.705 / 10.289 | 3.709 / 13.142 |
| Log-linear | No | 1.892 / 5.646 | 1.159 / 3.992 | 1.525 / 4.819 |
| Log-linear | Yes | 6.91e−13 / 3.99e−13 | 2.59e−13 / 1.87e−13 | 4.75e−13 / 2.93e−13 |

### Does each model get the change right?

For each target, calculate the gap $g=y_{tip}-y_{uniform}$ within each beam.
Gap MAE averages $|\hat g-g|$ over 200 pairs. A positive predicted gap
orders the pair correctly. Ties receive no credit. Negative prediction rates
use all 400 observations per target, without clipping.

| Model | Indicator | Correct order for each target | Gap MAE (mm / MPa) | Negative deflection / stress |
| --- | --- | ---: | ---: | ---: |
| Raw | No | 0% | 3.051 / 9.638 | 20.00% / 13.50% |
| Raw | Yes | 100% | 3.930 / 10.801 | 22.25% / 17.00% |
| Log-linear | No | 0% | 3.051 / 9.638 | 0% / 0% |
| Log-linear | Yes | 100% | 4.32e−13 / 2.12e−13 | 0% / 0% |

Without the indicator, every pair tied. With it, both models correctly
predicted a larger response under the tip load for every beam. The raw
model's gap MAE nevertheless increased for both targets.

## Interpretation

The result supports my prediction. For a fixed beam, changing $t$ from
0 to 1 adds the raw model's indicator coefficient to its prediction.
The fitted reductions are 3.191 mm and 9.631 MPa for **every** beam.
This improves uniform-load MAE but worsens tip-load MAE by more. Least
squares minimizes training squared error, so a better fit to that objective
need not improve validation MAE.

In log space the same addition becomes a multiplier in physical units.
If $A$ is the prediction in log units at $t=0$, the response is
$e^{A+bt}=e^A(e^b)^t$. Compare the fitted multiplier with the ratio
of the closed-form responses.

| Target | Tip | Uniform | Fitted $b$ | Fitted $e^b$ | Analytical ratio |
| --- | --- | --- | ---: | ---: | ---: |
| Deflection | $FL^3/(3EI)$ | $FL^3/(8EI)$ | −0.980829 | 0.375 | 3/8 |
| Peak stress magnitude | $FLc/I$ | $FLc/(2I)$ | −0.693147 | 0.500 | 1/2 |

The uniform load's resultant acts halfway along the beam, halving the
clamp moment. Deflection also depends on how curvature varies along the
span, so it falls to three eighths of the tip-load value.

For example, a beam that deflects 8 mm under a tip load should deflect 3 mm
under a uniform load. A beam that deflects 0.8 mm should deflect 0.3 mm.
The required reductions are 5 mm and 0.5 mm. One multiplier handles both.

The near-zero errors depend on these constant ratios and the analytical
labels. A binary indicator cannot by itself specify a variable load position
or a different intensity profile. The full coefficient tables are printed
by the experiment script.
