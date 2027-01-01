# Can quadratic regression match the network on unseen tapers?

## Prediction

My original ranking from lowest to highest deflection MAE was

1. Quadratic regression with separate curvatures
2. Neural network
3. Quadratic regression with shared curvature
4. Linear-only regression with the load–taper interaction from [Experiment 28](../28_taper_loads/README.md)

I put separate curvatures first because each load type could have its own
intercept, slope and curvature in log space.

**Before running the experiment**, I became less certain about the top two.
I wasn't sure whether a quadratic would capture enough of the taper
relationship to beat the neural network.

## What changes

Let $x=\ln r$ for tip-to-root height ratio $r$, and let $t$ be 0 for a
tip load or 1 for a uniformly distributed load. All models enforce cubic
length scaling through $g=\delta E I_{\mathrm{root}}/(F L^3)$.

$$
\ln\hat g=b+w_1x+w_2t+w_3tx+w_4x^2+w_5tx^2
$$

- **Linear interaction** omits both quadratic terms.
- **Shared curvature** adds $x^2$. The two loads can have different
  slopes at the same $x$, but their second derivatives are equal.
- **Separate curvatures** also adds $tx^2$. This gives each load its own
  quadratic in log space, equivalent to fitting two independent quadratics.
- **Network** learns $\ln g$ from $x$ and $t$ without explicit products.

In [regression.py](../../beam_design/ml/regression.py), continuous features
are logged before multiplication. The tuple
`("height_ratio", "height_ratio", "is_distributed")` therefore gives
$t(\ln r)^2$. Exponentiate the fitted response and restore the length
factor before computing errors in physical units.

## Method

Reuse Experiment 28's rectangular cantilevers with a 20 mm square root,
constant width, linear height taper and 70 GPa modulus. Apply either 10 N
downward at the tip or 10/L N/m along the span, with L in meters.
Downward deflection is positive. Use 32 Hermite elements. At 0.79 m
across all 39 ratios, the largest relative errors against independent
integration were 1.24e-6 for tip loading and 1.32e-7 for distributed
loading. At 64 elements these fell to 7.86e-8 and 8.54e-9. Both methods
assume linear Euler–Bernoulli bending.

Keep load pairs together. Train at 20 evenly spaced ratios from 0.25 to 1
and 28 lengths within 0.30–0.69 m (1,120 rows). Validation uses eight
other lengths at the same ratios (320 rows). Only 40 distinct model inputs
appear in training, and validation repeats those inputs. Test at the 19
midpoints between training ratios, with four held-out lengths in range
and ten longer lengths from 0.70 to 0.79 m (532 rows).

Fit by least squares on training data. Rerun the three-layer network
with 32 ReLU units per layer, training-only standardization, AdamW,
learning rate 0.001, batches of 128 and the final weights after 200 epochs.
The network column averages metrics across seeds 0, 1 and 2.

## Deflection MAE (mm)

| Lengths | Load | Linear interaction | Shared curvature | Separate curvatures | Network |
| --- | --- | ---: | ---: | ---: | ---: |
| Familiar | Tip | 0.005788 | 0.000987 | **0.000037** | 0.000553 |
| Familiar | Distributed | 0.002598 | 0.000333 | **0.000013** | 0.000338 |
| Longer | Tip | 0.016722 | 0.002851 | **0.000106** | 0.001598 |
| Longer | Distributed | 0.007507 | 0.000963 | **0.000037** | 0.000977 |

My original ranking matched the tip-load results in both length ranges.
Separate curvatures beat every network seed in every group. For distributed
loads, shared curvature narrowly beat the network mean, swapping second
and third place. On familiar lengths
the individual network MAEs were 0.000327, 0.000287 and 0.000401 mm.
Two seeds beat shared curvature. Three runs give limited evidence about
that close ranking.

## Why the extra coefficient matters

The shared fit assigns both loads a quadratic coefficient of −0.070396.
The separate fit gives −0.060098 for tip loading and approximately
−0.080695 for distributed loading. The difference is the fitted coefficient
of $tx^2$, −0.020597. The shared value falls between the two.

![Signed deflection errors by load and taper](../../figures/29_taper_curvature/curvature_errors.png)

For each load and taper, average $100(\hat\delta-\delta)/\delta$ across
the 14 test lengths. Positive values indicate too much predicted deflection.
The top row shows both quadratic fits and the network mean with one sample
standard deviation across seeds. At $r=0.625$, shared curvature overpredicts
tip loading by 0.152% and underpredicts distributed loading by 0.154%.
These opposing errors show what the shared coefficient misses.

The bottom row magnifies the separate fit. At the same taper its errors
are +0.004% and −0.006%. The remaining pattern shows that a quadratic is
still an approximation. The table includes the larger linear errors so
they need not compress the vertical scale here.

This tests interpolation in taper on the same grid used to diagnose
Experiment 28. A fresh grid would help confirm the ranking. Longer beams
amplify absolute errors through the known cubic factor. These models
do not have to learn how to extrapolate in length.

## Reproduce

Run from the repository root to regenerate the figure, coefficients,
individual seed metrics and summary.

```sh
python -m experiments.29_taper_curvature.experiment
```
