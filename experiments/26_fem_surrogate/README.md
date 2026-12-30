# Can a surrogate trained on FEM predict deflection at new lengths?

## Prediction

I expect the neural network to have lower tip deflection MAE both within
the training range and on longer beams. I think it can learn the taper
dependence better. As length increases, I expect taper to have a larger
effect on deflection, making the log-linear approximation less accurate
in millimeters.

## Method

Hold width and root height at 20 mm, Young's modulus at 70 GPa and the
downward tip load at 10 N. Height varies linearly from root to tip.
Cross each length from 30 to 79 cm in 1 cm steps with the same 20 equally
spaced tip-to-root height ratios $r$ from 0.25 to 1 (uniform).

- Train on 28 lengths from 30 to 69 cm (560 beams). Within that range,
  reserve lengths ending in 2 or 7 cm for validation (160 beams) and
  35, 45, 55 and 65 cm for interpolation testing (80 beams).
- Test extrapolation on 70–79 cm (200 beams). Only length is unfamiliar.
  Every interpolation point lies inside the training grid's convex hull.
- Use downward tip displacement from 32 cubic Hermite elements as the
  target. At 79 cm, the largest relative difference from independent
  integration across all ratios and both 32 and 64 elements was
  $1.24 × 10^{-6}$. Both methods assume linear Euler–Bernoulli bending.

Fit least squares and a three-layer ReLU network (32 units per hidden
layer) to log deflection using log length and log ratio. Standardize the
network inputs and target with training statistics. Train with AdamW
(learning rate 0.001, batch size 128) for 200 epochs, monitoring validation
loss and using the final weights. Invert the logs before scoring.

## Test results

| Lengths | Model | MAE (mm) | Mean absolute percentage error |
| --- | --- | ---: | ---: |
| Familiar | Log-linear | 0.00659 | 0.797% |
| Familiar | Neural network | 0.00329 | 0.444% |
| Longer | Log-linear | 0.01904 | 0.797% |
| Longer | Neural network | 0.07897 | 2.745% |

Network entries average the metrics of three separate fits (seeds 0, 1
and 2). All three beat regression on familiar lengths and lost to it on
longer beams. Longer-beam network MAE ranged from 0.03654 to 0.11372 mm.

### Where does the lower-error model change?

![Tip deflection MAE and MAPE by held-out length for regression and three neural network runs](../../figures/26_fem_surrogate/length_errors.png)

At each test length, the left panel averages absolute error in millimeters
across 20 taper ratios. The right panel averages each beam's absolute error
as a percentage of its FEM deflection (MAPE). Both vertical axes use log
scales. Each green dot averages the three seeds' errors at that length.
The caps show one sample standard deviation above and below the mean,
so they appear asymmetric on the log scale. The dashed line marks the
longest training beam.

At 0.70 m, the first length beyond training, the network still had lower
mean MAE (0.01479 vs. 0.01572 mm). At 0.71 m, regression pulled ahead
(0.01641 vs. 0.02406 mm) and stayed ahead through 0.79 m. The grid does
not locate the crossover more precisely. Regression MAPE stayed at 0.797%
while network MAPE rose from 0.685% at 0.70 m to 5.147% at 0.79 m.

## Interpretation

My prediction held for interpolation. I also expected the regression's
absolute error to grow, and it did. What I missed was how the same length
scaling affects both the taper approximation error and the deflection.

With fixed root geometry, load and material, tip deflection is
$δ = C L^3 g(r)$, where $C = F/(E I_{root})$. Every training length
has the same taper ratios, so regression can recover the cubic length
dependence even while approximating $g(r)$ with a power law. At a fixed
ratio, doubling length multiplies both the absolute taper error and
deflection by eight. Their ratio stays constant.

### Does the network preserve cubic length scaling?

![Effective length exponent across taper ratios for each network seed compared with the cubic reference](../../figures/26_fem_surrogate/length_exponent.png)

For each fixed taper ratio, compute the slope between adjacent lengths
1 cm apart on the full grid, including training and validation lengths.

$$
p = \frac{\ln(\hat{\delta}_2/\hat{\delta}_1)}{\ln(L_2/L_1)}
$$

Each diamond shows the mean exponent across taper ratios at the interval
midpoint. Shading spans the 10th to 90th percentiles across those ratios
within one run. The dotted line marks the expected exponent of 3. The fitted
log-linear exponent differed from 3 by less than $10^{-11}$ across all
intervals and taper ratios, so a single line represents both.

From 0.78 to 0.79 m, the mean exponents were 2.22, 2.82 and 2.42 for seeds
0, 1 and 2. All three networks predicted slower growth on average than
the cubic law requires. Seed 1 stayed closest to 3 on this interval and
had the lowest MAE across the longer beams. The slopes measure local
growth, so they cannot establish the sign of each beam's prediction error.

These results concern one grid and three
initializations. They don't establish performance on unseen taper ratios
or whether either model can reliably screen designs near a sag limit.

## Reproduce

From the repository root with the solver, data and learning dependencies
installed, run the following command to regenerate both figures and the table of per-run errors. The reported run used PyTorch 2.6.0
on CPU with one thread.

```sh
python -m experiments.26_fem_surrogate.experiment
```
