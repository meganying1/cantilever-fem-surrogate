# Do the models extrapolate beyond the range of training taper ratios?

## Revised prediction (after reviewing the results)

For taper extrapolation, I would rank the models from lowest to highest
deflection MAE as follows.

1. Quadratic regression with separate curvatures
2. Quadratic regression with shared curvature
3. Neural network
4. Linear regression with a load–taper interaction

I had forgotten that we explicitly supplied the cubic length dependence.
The network has to learn how taper affects deflection, so its performance
on longer beams tells me little about how well it will extrapolate to new
tapers. I would still put it ahead of the linear interaction because it
can capture curvature in the taper relationship.

## What changes

[Experiment 29](../29_taper_curvature/README.md) used unseen taper ratios
between the training ratios. Here, train on only the central range
$0.4\le r\le 0.8$ and test inside and outside it. The four models retain
the same definitions, including the known cubic length scaling

$$
g=\frac{\delta E I_{\mathrm{root}}}{F L^3},
\qquad
\hat\delta=\frac{F L^3}{E I_{\mathrm{root}}}\hat g.
$$

All models learn the taper factor from height ratio and binary load type.
The load-specific curvature is a fitted approximation, not an exact
physical taper law. Unlike the length experiments, extrapolating the
taper factor requires extrapolating a learned relationship.

## Method

Use the same rectangular beams, 20 mm square root, constant width,
70 GPa modulus, 32 Hermite elements, and equal total downward force of
10 N per beam as Experiment 29. Positive deflection is downward.
At the longest sampled length (0.69 m), compare independent moment
integration with FEM at each sampled ratio. The maximum relative errors
at 32 elements are 1.24e-6 (tip) and 1.32e-7 (distributed); at 64 elements,
7.86e-8 and 8.60e-9. Both methods share the linear Euler–Bernoulli assumptions.

| Split | Height ratios | Lengths (m) | Rows including both loads |
| --- | --- | --- | ---: |
| Training | 20 evenly spaced at 0.4–0.8 inclusive | 28 from 0.30–0.69 | 1,120 |
| Validation | 19 training-gap midpoints | 8 held-out lengths within 0.30–0.69 | 304 |
| Test below | 8 from 0.25 to 0.38125 | 0.35, 0.45, 0.55, 0.65 | 64 |
| Test interior | 19 at one quarter of each training gap | Same four | 152 |
| Test above | 8 from 0.825 to 1.0 | Same four | 64 |

All splits have disjoint ratios and lengths; all 35 test ratios also
differ from Experiment 29's held-out midpoints. Load pairs stay together.
Keeping test lengths identical across regions isolates taper coverage,
rather than changing both taper and length. With known length scaling,
training still contains only 40 distinct model inputs (20 ratios × two
loads); validation now has 38 distinct, previously unseen inputs.

Reuse the least-squares regressions and the same three-layer network
(32 ReLU units per layer, AdamW, 200 epochs, batch size 128, learning
rate 0.001, training-only standardization, seeds 0, 1 and 2) from
Experiment 29. The network uses final weights, not the test set for
model selection. The reported NN metrics average the three individual
seed metrics. The reported run used CPU PyTorch 2.5.1 in the local Anaconda environment.

## Results

Deflection MAE (mm), evaluated against FEM after restoring the length
factor:

| Taper range | Load | Linear interaction | Shared curvature | Separate curvatures | NN |
| --- | --- | ---: | ---: | ---: | ---: |
| Below | Tip | 0.024705 | 0.004092 | **0.000204** | 0.040869 |
| Below | Distributed | 0.009946 | 0.001205 | **0.000093** | 0.034788 |
| Interior | Tip | 0.001465 | 0.000260 | **0.000006** | 0.000453 |
| Interior | Distributed | 0.000675 | 0.000089 | **0.000001** | 0.000161 |
| Above | Tip | 0.005685 | 0.001084 | **0.000067** | 0.012753 |
| Above | Distributed | 0.002898 | 0.000378 | **0.000001** | 0.003122 |

Separate curvatures had the lowest MAE in every group and beat every
network seed. Shared curvature placed second in all six groups.
Outside the training range on either side, even the linear interaction
had lower MAE than the mean NN. The two quadratic fits ranked as I would
expect. The linear interaction and network reversed order relative to my
revised ranking. Individual network seeds sometimes beat the linear
interaction, so this is a comparison of mean performance, not every
individual run.

![Linear interaction and neural network extrapolation errors](../../figures/30_taper_extrapolation/network_errors.png)

For each load and ratio, compute the mean signed percentage error
$100(\hat\delta-\delta)/\delta$ across the four test lengths. Positive
means overprediction; negative means underprediction. The purple diamonds
show the mean signed error across three network seeds and the bars show
one sample standard deviation across seeds. The dashed vertical lines mark the training limits. The lower panels
show only unseen ratios inside those limits, with a narrower error scale. The NN's error and seed spread increase outside the
training range. At $r=0.25$, mean NN error is −7.04% for tip loading
and +17.78% for distributed loading, compared with +3.96% and +5.28%
for the linear interaction. The sign of the mean is not the MAE;
opposing errors across seeds can cancel.

![Shared and separate curvature extrapolation errors](../../figures/30_taper_extrapolation/curvature_errors.png)

The quadratic errors need a different vertical scale. Shared curvature
underpredicts tip deflection by 0.647% at $r=0.25$ and overpredicts
distributed deflection by 0.617%. Allowing separate curvatures reduces
these errors to +0.036% and −0.070%. The bottom panels magnify the
separate-curvature residuals eight times to reveal the remaining
systematic error.

Separate curvatures are a strong inductive bias for this smooth,
one-dimensional taper relationship. They are not necessarily better
for a more complex geometry or a wider extrapolation range. The lower
and upper intervals differ in width both in $r$ and $\ln r$, and the
response magnitudes change with taper, so their absolute MAEs alone
do not establish that tapering in one direction is intrinsically harder.
Only three network seeds were run, and the exact network ranking may
depend on training settings and software version.

## Reproduce

From the repository root:

```sh
python -m experiments.30_taper_extrapolation.experiment
```

The command regenerates the two figures and prints fitted coefficients,
individual seed metrics, group MAE and mean absolute percentage errors,
and signed errors per taper ratio.
