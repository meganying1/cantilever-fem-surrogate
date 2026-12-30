# Does learning only the taper effect improve FEM predictions?

## Prediction

1. Taper-only neural network
2. Taper-only and original log-linear regression (tie)
3. Original neural network trained on both length and taper ratio

I made this ranking after reviewing the results and the taper equation.
The taper-only network can approximate the nonlinear taper dependence
while enforcing cubic length scaling. Both regressions assume the same
power law for taper, and the original regression already learned the
cubic dependence on length.

**Earlier four-model ranking, lowest to highest MAE**

1. Taper-only log-linear regression
2. Taper-only neural network
3. Original log-linear regression
4. Original neural network

I added this ranking after discussing the initial results and checking
whether removing length helped regression.

**Original three-model prediction**

I expect the taper-only network to beat both models on longer beams
because it no longer needs to learn how deflection scales with length.
I'm unsure which model will do best within the training length range.

## What changes

In [Experiment 26](../26_fem_surrogate/README.md), the network learned
the dependence on both length $L$ and tip-to-root height ratio $r$.
Its predicted deflection grew too slowly on longer beams. Here I use the
known cubic dependence to turn the FEM target into a dimensionless quantity.

$$
g(r) = \frac{\delta_{\mathrm{FEM}} E I_{\mathrm{root}}}{F L^3},
\qquad
\hat\delta = \frac{F L^3}{E I_{\mathrm{root}}}\hat g(r)
$$

Both taper-only models map $\ln r$ to $\ln g$. Exponentiate each prediction and
restore the length factor before measuring errors. The original network
and log-linear regression both map $(\ln L, \ln r)$ to $\ln\delta$.

## Method

- Keep Experiment 26's 20 mm square root, constant width, linear height
  taper, 70 GPa modulus and 10 N downward tip force. Generate downward tip
  deflection with 32 cubic Hermite elements. Across all 39 ratios at 0.79 m,
  the largest relative difference from independent integration was
  $1.24 \times 10^{-6}$ using 32 or 64 elements. Both calculations assume
  linear Euler–Bernoulli bending.
- Keep the 560 training and 160 validation rows. Training spans 0.30–0.69 m
  with 20 evenly spaced ratios from 0.25 to 1. For the taper-only network,
  the 28 training lengths repeat the same 20 distinct inputs. Validation
  also repeats those inputs, so it cannot test interpolation in taper.
- Keep the four held-out lengths (0.35, 0.45, 0.55 and 0.65 m) and ten
  longer lengths (0.70–0.79 m in 0.01 m steps). At each, test the 20
  original ratios and the 19 midpoints between adjacent ratios. Only test
  rows use midpoints. They test interpolation within the taper range.
- Fit both regressions by ordinary least squares and train each network with three 32-unit
  ReLU hidden layers, AdamW, learning rate 0.001, batch size 128 and 200
  epochs. Standardize logged network data using training statistics only.
  Monitor validation loss and use final weights for seeds 0, 1 and 2.

## Test results

Each entry gives **MAE in mm** followed by mean absolute percentage
error (MAPE) in parentheses. Average each network's metrics across runs.

| Lengths | Ratios | Beams | Both log-linear fits | Original network | Taper-only network |
| --- | --- | ---: | ---: | ---: | ---: |
| In range | Seen | 80 | 0.006589 (0.797%) | 0.003293 (0.444%) | 0.000495 (0.062%) |
| In range | Unseen | 76 | 0.005788 (0.726%) | 0.003232 (0.439%) | 0.000692 (0.084%) |
| Longer | Seen | 200 | 0.019038 (0.797%) | 0.078973 (2.745%) | 0.001430 (0.062%) |
| Longer | Unseen | 190 | 0.016722 (0.726%) | 0.077116 (2.729%) | 0.001999 (0.084%) |

The taper-only network had the lowest MAE in all four groups for every
seed. This supports my original prediction for longer beams. On unseen
ratios, the taper-only network reduced mean MAE relative to the original
network by 79% within the training length range and 97% on longer beams.
The revised ranking matches both longer-beam groups. Within the training
length range, the original network beat both regressions, which tied
to numerical precision in all four groups.

At fixed taper, the same cubic length factor multiplies the true and
predicted response. It cancels in the relative error. That explains why
taper-only MAPE stays at 0.084% on unseen ratios even as absolute error
grows with length. The new ratios still matter because the network has
to estimate the taper function between training points.

## Why did the regressions tie?

Every training length occurs with every taper ratio. On this balanced
grid, the full regression can fit the length exponent independently of
how closely a power law describes taper. It learned 3.000000000009.
Both regressions learned the same taper exponent, $-0.673605$.
After reconstruction, both therefore predict essentially the same
relationship, $\hat\delta = A L^3 r^{-0.673605}$. Across 546 test beams,
their largest prediction difference was $1.94 \times 10^{-11}$ mm.

Enforcing cubic scaling fixes a weakness of the original network.
For regression, the remaining limitation is the single power law in
$r$. The taper-only network can learn a more flexible function of $r$.

### Is the taper relationship linear in log space?

![Taper-only model predictions and signed errors against beam theory at 19 unseen ratios](../../figures/27_taper_generalization/log_taper.png)

The upper panel compares the taper factor from beam theory (black) with
the fitted regression (dashed blue) and the network's mean log prediction
(purple diamonds). Read the tip-to-root height ratio $r$ at the top
and $\ln r$ at the bottom. The log-linear model fits one straight line.

$$
\ln \hat g(r) = -1.084013 - 0.673605\ln r
$$

The lower panel shows signed error, $100(\hat g(r)/g(r)-1)$, relative to
independent integration of beam curvature. The dashed blue curve crosses
zero near $r=0.34$ and $r=0.79$. Vertical dashed lines mark these
crossings in both panels. Regression overpredicts outside the two lines
and underpredicts between them. At $r\approx0.507$, regression is 1.05% low while the network's
mean signed error is +0.034%. The 19 markers per model correspond to
the unseen ratios. The continuous regression curve also covers the
endpoints of the training range.

**How to read the purple bars.** At $r\approx0.428$, the three network
runs had signed errors of −0.288%, −0.080% and +0.313%. Their mean was
−0.019%, but the mean absolute error in percentage terms was 0.227%.
The bar spans one sample standard deviation (0.305 percentage points)
on either side of the signed mean. At $r=0.625$, all three errors were
within 0.016% of zero. The difference in bar lengths shows how much
the runs disagree at each ratio. Three seeds give only a rough estimate
of this variation. The table above uses absolute errors against FEM
to rank models.

## What happens at unseen taper ratios as length increases?

![Deflection MAE and MAPE versus length for the four models at unseen taper ratios](../../figures/27_taper_generalization/taper_errors.png)

Each point averages error across the 19 unseen ratios at one held-out
length. Both vertical axes use log scales. Blue circles represent both
regressions. Network markers show the mean across three seeds with bars
spanning one sample standard deviation. The dashed line marks the
longest training beam.

At 0.79 m, mean absolute error was 0.002373 mm for the taper-only network,
0.019851 mm for either regression and 0.160675 mm for the original network.
The percentage errors show why the gap widens. The original network's
MAPE reached 5.126%, while the taper-only network and both regressions
held steady at 0.084% and 0.726%, respectively.

This comparison uses one grid and three seeds. It tests the benefit of
enforcing a known scaling law on this beam family. It leaves extrapolation
outside the taper range and performance near a design limit open.

## Reproduce

From the repository root with the solver, data and learning dependencies
installed, run the following command to regenerate both figures and print
the mesh check, fitted exponents, errors by length, per-run metrics and means. The reported
run used CPU PyTorch 2.6.0 with one thread.

```sh
python -m experiments.27_taper_generalization.experiment
```
