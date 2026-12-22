# Can a model trained on rectangles predict eight unseen shapes?

## Prediction

I expect a model trained on rectangles to generalize especially well when
the new shapes fall within the training distribution. I think log-linear
regression will transfer equally well because all shapes use E, L, I, F
and |c|. I expect raw regression to transfer poorly because it does not
accurately represent the relationship between the inputs and the outputs.

## Experimental design and controls

Run from the repository root.

```sh
python -m beam_design.dataset --sections
python -m experiments.15_section_generalization.experiment
python -m experiments.15_section_generalization.plot
```

Skip generation if the [Experiment 14](../14_multi_section_regression/README.md)
splits already exist. Keep its uniform tip load, bending and bracing assumptions,
five features and preprocessing. Each fit uses its own training statistics.
All three fits share the same 200 validation rows per family. The 900 test
rows remain reserved. Only the rectangle-only fit sees eight unfamiliar
families at validation.

Compare 700 rectangles with 700 mixed training rows sampled without replacement
(78 each from the first seven families and 77 each from L and U, seeds 15–23
in dataset order). Compare that mixed subset with all 6,300 training rows
to examine sample count. One matched draw controls count but leaves sampling
variability and changes the distribution of physical features.

## Which geometries can a rectangle match?

![Feasible rectangle band and fraction of each validation family outside it](../../figures/15_section_generalization/features.png)

Each dot represents one of 1,600 nonrectangular validation beams. A matching
rectangle must have height h = 2|c| and width b = 12I/h³. The blue band
covers heights of 5–100 mm and widths of 5–50 mm. A 20 mm solid circle
requires a width of 11.78 mm. A 6 mm circle requires only 3.53 mm, below
the minimum even though I and |c| each lie within their theoretical ranges.

Of 200 beams per family, 185 L-sections and 30 hollow rectangles fall
outside the band. The band represents theoretical feasibility for two
features. Even a point inside it can lie outside the five-dimensional
convex hull of the 700 sampled training rectangles.

## Generalization to eight unseen families

Both models trained on the same 700 rectangles. The following MAEs use
only the 1,600 nonrectangular validation beams.

| Model | Tip deflection MAE (mm) | Peak stress MAE (MPa) |
| --- | ---: | ---: |
| Raw linear | 5.67 | 32.17 |
| Log-linear | 7.75e−13 | 1.15e−12 |

All three log fits recover the same slopes in order L, I, |c|, F, E.
Deflection has (3, −1, 0, 1, −1) with intercept −1.098612. Stress has
(1, −1, 1, 1, 0) with intercept 0 to six decimals. On the 1,600 nonrectangles
the rectangle-only log fit has maximum relative errors of 1.58e−13 and
3.99e−14 respectively. Differences at this scale reflect numerical precision.

## Training diversity and sample count

![Change in raw MAE from rectangle-only training by family](../../figures/15_section_generalization/training_strategies.png)

Each point shows mixed MAE minus rectangle-only MAE on the same 200 beams.
Negative values favor mixed training. The rows follow the geometry plot
above. L-, T- and U-sections fall outside the rectangle band most often.
They are also the only families where both mixed fits lower both errors.
For example, at equal sample count, mixing shapes lowers L-section stress
MAE by about 9 MPa but raises C-channel stress MAE by about 9 MPa.

Comparing the two mixed fits shows what changes when sample count increases
ninefold. Those changes are generally smaller than the differences between
rectangle-only and mixed training at the same size. One draw per strategy
cannot establish whether that pattern holds across random seeds.

### Absolute errors by family

The overall row here includes the 200 held-out rectangles as well as the
1,600 nonrectangular beams.

MAE pairs below give **tip deflection in mm / peak stress in MPa**.
The script also reports maximum relative errors for every model and family.

| Family | Rectangles 700 raw | Mixed 700 raw | Mixed 6300 raw | Rectangles 700 log | Mixed 700 log | Mixed 6300 log |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rectangle | 4.88 / 16.6 | 5.99 / 30.7 | 5.85 / 34.3 | 6.84e-13 / 5.73e-13 | 7.19e-14 / 1.35e-13 | 9.72e-14 / 1.26e-13 |
| Circle | 5.02 / 25.2 | 5.82 / 30.8 | 5.73 / 32.2 | 7.82e-13 / 1.02e-12 | 7.85e-14 / 2.19e-13 | 1.01e-13 / 2.86e-13 |
| HollowCircle | 4.41 / 20.4 | 5.11 / 25 | 5.08 / 26.7 | 6.63e-13 / 7.83e-13 | 6.75e-14 / 1.79e-13 | 8.65e-14 / 2.32e-13 |
| HollowRectangle | 5.36 / 24.8 | 5.77 / 32 | 5.71 / 34.9 | 6.43e-13 / 8.45e-13 | 6.71e-14 / 1.65e-13 | 8.74e-14 / 2.5e-13 |
| IBeam | 5.95 / 23.5 | 6.72 / 30 | 6.62 / 31.4 | 9.21e-13 / 9.09e-13 | 8.97e-14 / 2.32e-13 | 1.29e-13 / 2.12e-13 |
| CChannel | 4.97 / 16.6 | 5.94 / 25.9 | 5.8 / 28.7 | 6.25e-13 / 5.91e-13 | 6.08e-14 / 1.38e-13 | 8.62e-14 / 1.45e-13 |
| TSection | 6.67 / 50.6 | 5.97 / 46.6 | 5.71 / 46.7 | 7.52e-13 / 1.63e-12 | 6.93e-14 / 3.83e-13 | 9.4e-14 / 5.11e-13 |
| LSection | 7.63 / 59.9 | 6.45 / 50.9 | 6.17 / 50.3 | 9.48e-13 / 2.02e-12 | 9.34e-14 / 5.02e-13 | 1.3e-13 / 5.46e-13 |
| UChannel | 5.34 / 36.3 | 5 / 33.8 | 4.9 / 35.5 | 8.68e-13 / 1.37e-12 | 8.23e-14 / 3.27e-13 | 1.27e-13 / 3.82e-13 |
| Overall | 5.58 / 30.4 | 5.86 / 34 | 5.73 / 35.6 | 7.65e-13 / 1.08e-12 | 7.56e-14 / 2.53e-13 | 1.04e-13 / 2.99e-13 |

## Interpolation and extrapolation

Use the 700 rectangles as a fixed reference. Check each coordinate against its
observed min and max. Then ask whether a validation point can be expressed
as a weighted average of training points with nonnegative weights summing
to one. That defines convex-hull interpolation. Check raw and natural-log
coordinates separately, scaling each axis to unit range for conditioning.
The hull is a finite-sample diagnostic. It can span sparse regions, and
even a new rectangle can fall outside it.

| Family | Within all five ranges | Inside raw hull | Inside log hull |
| --- | ---: | ---: | ---: |
| Rectangle | 197 | 120 | 115 |
| Circle | 177 | 99 | 107 |
| HollowCircle | 182 | 73 | 92 |
| HollowRectangle | 184 | 122 | 129 |
| IBeam | 186 | 114 | 116 |
| CChannel | 186 | 113 | 118 |
| TSection | 171 | 4 | 9 |
| LSection | 166 | 0 | 0 |
| UChannel | 182 | 16 | 27 |

For rectangles, h = 2|c| and b = 12I/h³. Thus I and |c| together imply a
width that can fall outside the sampled rectangle range even when both
coordinates look familiar. The L-section rows illustrate the joint coverage
gap. The script prints counts outside each individual bound.

| Nonrectangle region in each model's own coordinates | Raw count | Raw MAE (mm / MPa) | Log count | Log MAE (mm / MPa) |
| --- | ---: | ---: | ---: | ---: |
| Inside rectangle hull | 541 | 3.776 / 10.04 | 598 | 3.64e−13 / 4.12e−13 |
| Within ranges but outside hull | 893 | 6.298 / 34.60 | 836 | 1.00e−12 / 1.34e−12 |
| Outside at least one range | 166 | 8.434 / 91.21 | 166 | 1.12e−12 / 2.80e−12 |

### Comparing raw fits on the same beams

The table and figure use the same five-dimensional rectangle hull in raw
coordinates for all three fits. A beam outside the rectangle ranges may
still be familiar to a mixed fit. Each pair gives deflection MAE in mm
and peak stress MAE in MPa.

| Coverage region | 700 rectangles | 700 mixed | 6,300 mixed |
| --- | ---: | ---: | ---: |
| Inside hull | 3.78 / 10.04 | 5.19 / 21.31 | 5.11 / 24.15 |
| Within ranges but outside hull | 6.30 / 34.60 | 6.07 / 33.97 | 5.93 / 35.21 |
| Outside at least one range | 8.43 / 91.21 | 6.79 / 79.07 | 6.51 / 76.85 |

![Deflection MAE in mm and peak stress MAE in MPa by rectangle training coverage](../../figures/15_section_generalization/coverage_errors.png)

### Response magnitude and normalized error

For the raw model trained on 700 rectangles, normalized MAE (NMAE) divides
each region's MAE by its mean analytical response and multiplies by 100.
Each pair below gives deflection first and peak stress second.

| Coverage region | Mean response (mm / MPa) | MAE (mm / MPa) | NMAE (% / %) |
| --- | ---: | ---: | ---: |
| Inside hull | 2.43 / 11.93 | 3.78 / 10.04 | 155.6 / 84.1 |
| Within ranges but outside hull | 6.99 / 43.59 | 6.30 / 34.60 | 90.1 / 79.4 |
| Outside at least one range | 7.49 / 96.71 | 8.43 / 91.21 | 112.6 / 94.3 |

For rectangle-only training, stress MAE rises from 10.04 MPa inside the
hull to 91.21 MPa outside the ranges. Mean analytical stress also rises
from 11.93 to 96.71 MPa, so normalized stress MAE increases from 84.1%
to 94.3%. For deflection the ranking reverses. Absolute MAE rises from
3.78 to 8.43 mm while normalized MAE falls from 155.6% to 112.6%.
The larger absolute errors alone overstate the evidence for a general
loss of accuracy with extrapolation.

## Typical errors and large errors

The following raw regression metrics use only the 1,600 nonrectangular validation beams.
RMSE is the square root of the mean squared residual. Median and P95 are
the 50th and 95th percentiles of absolute error, computed separately
for each target.

| Target | Training | MAE | RMSE | Median | P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Deflection (mm) | 700 rectangles | 5.67 | 9.57 | 3.18 | 17.80 |
| Deflection (mm) | 700 mixed | 5.85 | 9.14 | 3.70 | 16.85 |
| Deflection (mm) | 6,300 mixed | 5.71 | 9.06 | 3.56 | 16.68 |
| Stress (MPa) | 700 rectangles | 32.17 | 72.14 | 11.28 | 145.05 |
| Stress (MPa) | 700 mixed | 34.37 | 65.27 | 19.98 | 110.31 |
| Stress (MPa) | 6,300 mixed | 35.79 | 64.15 | 21.33 | 111.60 |

At equal sample count, mixed training raises median stress error by
8.69 MPa but lowers P95 by 34.74 MPa. Both mixed fits have higher MAE
and lower RMSE than the rectangle-only fit for both targets. Squaring
errors gives the largest misses more weight. These summary statistics
do not identify which beams improved or prove that the choice of loss
caused the tradeoff.

## Interpretation and limitations

The rectangle-only raw fit already misses held-out rectangles by 4.88 mm
and 16.58 MPa on average. Across unseen shapes those errors rise to 5.67 mm
and 32.17 MPa. Inside the raw hull both errors are actually smaller than on
held-out rectangles overall. The shift in feature combinations matters.
Absolute error also depends on response scale, so these comparisons alone
cannot assign a causal penalty to unfamiliar shapes.

At equal size, mixed training gives 5.85 mm and 34.37 MPa on nonrectangles.
Using all mixed rows gives 5.71 mm and 35.79 MPa. The raw fit trades accuracy
between regions. For instance, outside the rectangle ranges, stress MAE
falls from 91.21 to 76.85 MPa with full mixed training, while inside the
raw hull it rises from 10.04 to 24.15 MPa.

The log fit extrapolates accurately here because the same power laws generated
every target. Rectangle dimensions vary independently enough to identify the
exponents. Geometry changes which feature combinations occur, while the
response at fixed inputs stays the same. These results do not establish
transfer to unbraced angles, torsion or other physics absent from the labels.
