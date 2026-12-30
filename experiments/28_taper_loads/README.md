# Does the effect of taper depend on load type?

## Prediction

I expect higher deflection MAE without the interaction because the regression
cannot accommodate the nonlinear relationship between load type and taper ratio.
I expect the distributed-to-tip deflection ratio to decrease as the tip gets
thinner. I also expect the neural network to have higher deflection MAE
than the log-linear regression with the interaction.

## What changes

Keep [Experiment 27](../27_taper_generalization/README.md)'s cubic length
scaling. Apply two separate downward loads to each beam, a tip force of
$F=10$ N and a uniform load of $F/L$ N/m. Let $t=0$ for tip loading and
$t=1$ for distributed loading. The tip-to-root height ratio is $r$.

$$
g(r,t)=\frac{\delta E I_{\mathrm{root}}}{F L^3}, \qquad
\ln \hat g=b+w_r\ln r+w_t t+w_{rt}t\ln r
$$

The shared-slope regression omits the last term. The interaction regression
includes it. The network learns $\ln g$ from $\ln r$ and $t$ without an
explicit product. All models restore deflection in meters before scoring.

## Method

- Use a 20 mm square root, constant width, linearly varying height and
  $E=70$ GPa. Downward deflection is positive. Generate labels with 32
  cubic Hermite elements. At 0.79 m, check all 39 ratios against independent
  integration of bending curvature. Maximum relative errors at 32 and 64
  elements were $1.24\times10^{-6}$ and $7.86\times10^{-8}$ for tip loads,
  and $1.32\times10^{-7}$ and $8.54\times10^{-9}$ for distributed loads.
  Both methods assume linear Euler–Bernoulli bending.
- Keep each load pair in the same split. Use 20 evenly spaced ratios
  from 0.25 to 1 at 28 training lengths (1,120 rows) and eight validation
  lengths (320 rows) within 0.30–0.69 m. Validation repeats the same
  40 distinct model inputs, so it cannot measure interpolation in taper.
- Test only at the 19 midpoints between training ratios. Use four familiar-range
  lengths (0.35, 0.45, 0.55 and 0.65 m) and ten longer lengths (0.70–0.79 m
  in 0.01 m steps), giving 76 and 190 cases per load respectively.
- Fit both regressions by ordinary least squares. Train three 32-unit ReLU
  hidden layers with AdamW, learning rate 0.001, batch size 128 and seeds
  0, 1 and 2. Standardize with training statistics, monitor validation loss
  and use the final weights after 200 epochs.

## Test results

Each cell gives tip deflection **MAE in mm** with MAPE in parentheses.
Network entries average the three runs' metrics.

| Lengths | Load | Shared slope | Interaction | Network |
| --- | --- | ---: | ---: | ---: |
| Familiar | Tip | 0.024990 (3.155%) | 0.005788 (0.726%) | 0.000553 (0.073%) |
| Familiar | Distributed | 0.008021 (2.866%) | 0.002598 (0.977%) | 0.000338 (0.129%) |
| Longer | Tip | 0.072203 (3.155%) | 0.016722 (0.726%) | 0.001598 (0.073%) |
| Longer | Distributed | 0.023174 (2.866%) | 0.007507 (0.977%) | 0.000977 (0.129%) |

The interaction reduced MAE by 77% for tip loads and 68% for distributed
loads in both length ranges, supporting my prediction about the two regressions.
Contrary to my prediction, the network beat the interaction regression for
both loads in both length ranges across all three seeds.
Longer beams amplify absolute errors through $L^3$. Relative errors stay
the same to the precision shown because all models enforce that scaling.

## Why the interaction helps

At a fixed length and taper, dividing the two predictions cancels the
length factor and the shared taper term.

$$
\frac{\hat\delta_{\mathrm{distributed}}}{\hat\delta_{\mathrm{tip}}}
= e^{w_t}r^{w_{rt}}
$$

| Regression | Tip slope | Distributed slope | Predicted ratio |
| --- | ---: | ---: | --- |
| Shared slope | −0.584325 | −0.584325 | 0.341939 |
| Interaction | −0.673605 | −0.495046 | $e^{-0.975600}r^{0.178559}$ |

The positive interaction coefficient makes the distributed slope less
negative. As the tip gets thinner, both deflections increase, but tip loading
is more sensitive. At position $x$ from the clamp, the distributed bending
moment divided by the tip-load moment is $(L-x)/(2L)$ for $x<L$.
Thinning the outer span increases compliance where that ratio is smallest.
The uniform-beam value of $3/8$ at $r=1$ is a reference outside the midpoint
test set.

![Deflection ratios and signed errors at unseen tapers](../../figures/28_taper_loads/load_ratio.png)

The dotted orange line shows the shared slope and the dashed blue line
shows the interaction regression. Purple diamonds show the network mean.
The top panel shows the mean distributed-to-tip deflection ratio across
14 matched lengths at each unseen taper. At $r=0.270$, FEM gives 29.67%,
the shared slope gives 34.19% and the interaction gives 29.83%.
The bottom panel shows $100(\hat R-R_{\mathrm{FEM}})$ in percentage points,
where $R$ is the load ratio. The interaction overpredicts by 0.16 percentage
points at that taper. The larger shared-slope errors are omitted here so
the smaller differences remain visible.

The vertical dashed lines mark approximate zero crossings of the interaction
error, interpolated between adjacent test ratios. The interaction overpredicts
the ratio below $r\approx0.35$ and above $r\approx0.80$, and underpredicts
in between. These crossings depend on the fitted model and training grid.

## Does the interaction help at every taper?

![Signed deflection errors for each load](../../figures/28_taper_loads/deflection_errors.png)

The left column shows tip loads and the right shows distributed loads.
The top row compares all three models. The bottom row repeats the
interaction regression and network on a tighter scale to show variation
near zero. Compare the two loads on the same vertical scale within each row.

For each taper and load, average
$100(\hat\delta-\delta_{\mathrm{FEM}})/\delta_{\mathrm{FEM}}$ across
the 14 lengths. Positive values mean too much downward deflection.
In both figures, purple diamonds show the mean of the three network runs
and bars show one sample standard deviation across seeds. The table takes
absolute errors before averaging, so opposite signs cannot cancel.

At $r=0.270$, the shared slope underpredicts tip-load deflection by 5.10%
and overpredicts distributed-load deflection by 9.35%. The interaction
reduces those errors to +1.60% and +2.14%. Both predictions are high,
so the ratio alone hides much of the error.

The interaction improves average accuracy but can hurt locally. At
$r=0.625$ under tip loading, the shared slope is closer to FEM
(−0.18% versus −0.86%). The interaction still fits one power law per
load. The network can vary its slope within each load type.

## Reproduce

Run from the repository root to generate the FEM labels, print the fitted
coefficients and metrics, and regenerate both figures.

```sh
python -m experiments.28_taper_loads.experiment
```
