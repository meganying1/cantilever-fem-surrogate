# Taper threshold for peak stress

Does FEM predict that peak bending stress leaves the clamp exactly when
`r_b + 2 r_h < 2` for the rectangular cantilevers tested here?

## Method

Follow the [setup instructions](../../README.md#experiments) and run this
command from the project root.

```sh
python -m experiments.09_taper_peak_threshold.experiment
```

Each cantilever is 300 mm long with a 10 N tip load and E = 70 GPa. The root is a
20 × 40 mm rectangle, and the width and height taper linearly to tip-to-root
ratios `r_b` and `r_h`. The first sweep keeps the width fixed (`r_b = 1`). The
second uses `r_b` = 0.8, 0.5 and 0.2, and the third tapers both by the same
ratio, `r_b = r_h = r`. Each row sets `r_b + 2 r_h` to 2.10, 2.02,
2.00, 1.98 or 1.90, so the sweep crosses the predicted boundary from both sides
and lands on it exactly. FEM uses 32 elements, and its peak is the largest of
641 evenly spaced stress magnitudes. The experiment treats a peak within
0.1 mm of the clamp as a root maximum to allow for numerical rounding.

## Prediction

I expect the peak to move away from the clamp when `r_b + 2 r_h < 2` because
the section modulus initially falls faster than the bending moment. At equality
I expect the peak to stay at the clamp.

### Derivation

With `M = F (L - x)`, `y = h / 2` and `I = b h³ / 12`, the stress along a beam
whose width and height both taper is

`sigma(x) = M y / I = 6 F (L - x) / (b(x) h(x)²)`.

Writing `a = 1 - r_b`, `c = 1 - r_h` and `t = x / L`, so that
`b(t) = b_root (1 - a t)` and `h(t) = h_root (1 - c t)`, this becomes

`sigma(t) ∝ (1 - t) / ((1 - a t) (1 - c t)²)`.

- **Why `r_b + 2 r_h < 2`:** moving out from the root, the moment falls at
  relative rate 1. The section modulus `b h² / 6` falls at relative rate
  `a + 2 c`, because h is squared. Stress rises off the root only if the section
  weakens faster than the moment drops, `a + 2 c > 1`, which rearranges to
  `r_b + 2 r_h < 2`.
- **Why `r_h < 0.5` with fixed width:** with `r_b = 1` the condition becomes
  `2 r_h < 1`. At `r_h = 0.5`, the section modulus and moment have the same
  initial fractional rate of decrease, `2(1 - r_h) = 1`. The stress slope
  is zero at the clamp and negative farther along the beam. The moment at
  the free tip is zero for every taper in this experiment.
- **Why `r < 2/3` with equal ratios:** with `r_b = r_h = r` the condition becomes
  `3 r < 2`. The whole section scales by r, so the section modulus falls as its
  cube, the same as a solid circle, which has the same 2/3 threshold.
- **No peak further out:** the sign of `d sigma / dt` is the sign of
  `Q(t) = 2 a c t² - c (1 + 3 a) t + (a + 2 c - 1)`. `Q(1) = -r_b r_h < 0` and Q
  is convex, so if `Q(0) <= 0` it stays negative and stress only falls. This
  includes the boundary `r_b + 2 r_h = 2`, where the root slope is zero but the
  root is still the peak. If `Q(0) > 0`, the peak is at the zero of Q in (0, 1),
  which is `t = (2 c - 1) / c` for a height-only taper.

## Results

![FEM peak stress locations in millimeters from the clamp. All five taper configurations show interior peaks at 1.90 and 1.98 and clamp peaks at 2.00, 2.02 and 2.10.](../../figures/09_taper_peak_threshold/peak_location_vs_taper.png)

The analytical threshold correctly predicted the peak region for **all 25
FEM cases**. All 10 cases below 2 peaked inside the span. All 15 cases at or
above 2 peaked at the clamp, including the five exactly at the threshold.

The horizontal axis shows the five tested values of `r_b + 2 r_h` on a
linear scale. The dashed line marks the predicted threshold at 2.00.
The vertical axis gives the FEM peak location in millimeters from the clamp.
Each color represents a taper configuration.

Only cases with identical values on both axes form a cluster. Read both
coordinates at the small dark center. The colored dots around it identify
the configurations that share that result. For example, three cases at 1.98
share a sampled peak at 9.4 mm. At 2.00, all five cases peak at 0 mm.

At 1.90, the five FEM peaks range from 38.4 to 65.6 mm from the clamp.
At 1.98, that range shrinks to 9.4–18.8 mm. All five peaks stay at the
clamp at 2.02 and 2.10. The taper parameter predicts whether
the peak moves into the span. Its precise location also depends on the
individual width and height ratios.

The points show the five tested parameter values. The analytical derivation
gives the exact threshold. The FEM results support it at the sampled values,
with no simulations between 1.98 and 2.00.

Regenerate the figure from the repository root with
`python -m experiments.09_taper_peak_threshold.plot`. The generator runs
`fem_peak` on the same 25 geometries as the experiment.

### Peak location accuracy

The largest absolute location difference was about **2.5 mm**. For equal
ratios of `1.90/3`, FEM placed the peak at 38.4 mm and the analytical solution
at 40.9 mm. The FEM peak stress differed by only −0.00076%. A nearly flat
stress profile allows small stress errors to change which position has the
largest value. This comparison uses one mesh and does not establish convergence
of the peak position.

### Numerical results

Distances are measured from the clamp. “Predicted x” comes from the zero of
`Q` or the clamp criterion, and “Peak x” comes from the analytical stress
calculation. “FEM vs analytical” is the signed relative error in peak stress,
`FEM peak stress / analytical peak stress - 1`. Ratios are rounded for display.

| r_b | r_h | r_b + 2 r_h | I tip / root | Predicted x (mm) | Peak x (mm) | FEM peak x (mm) | Peak / root | FEM vs analytical |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0 | 0.55 | 2.10 | 0.166 | 0 | 0 | 0 | 1.0000 | 2.4e-05 |
| 1.0 | 0.51 | 2.02 | 0.133 | 0 | 0 | 0 | 1.0000 | 6.4e-06 |
| 1.0 | 0.50 | 2.00 | 0.125 | 0 | 0 | 0 | 1.0000 | 1.6e-06 |
| 1.0 | 0.49 | 1.98 | 0.118 | 11.8 | 11.8 | 11.7 | 1.0004 | 4.7e-08 |
| 1.0 | 0.45 | 1.90 | 0.091 | 54.5 | 54.5 | 54.4 | 1.0101 | -4.6e-07 |
| 0.8 | 0.65 | 2.10 | 0.220 | 0 | 0 | 0 | 1.0000 | 4.5e-05 |
| 0.8 | 0.61 | 2.02 | 0.182 | 0 | 0 | 0 | 1.0000 | 3.2e-05 |
| 0.8 | 0.60 | 2.00 | 0.173 | 0 | 0 | 0 | 1.0000 | 2.8e-05 |
| 0.8 | 0.59 | 1.98 | 0.164 | 9.2 | 9.2 | 9.4 | 1.0003 | 2.9e-05 |
| 0.8 | 0.55 | 1.90 | 0.133 | 43.2 | 43.2 | 44.1 | 1.0078 | -1.2e-05 |
| 0.5 | 0.80 | 2.10 | 0.256 | 0 | 0 | 0 | 1.0000 | 5.2e-05 |
| 0.5 | 0.76 | 2.02 | 0.219 | 0 | 0 | 0 | 1.0000 | 4.5e-05 |
| 0.5 | 0.75 | 2.00 | 0.211 | 0 | 0 | 0 | 1.0000 | 4.3e-05 |
| 0.5 | 0.74 | 1.98 | 0.203 | 9.3 | 9.3 | 9.4 | 1.0003 | 4.5e-05 |
| 0.5 | 0.70 | 1.90 | 0.171 | 42.4 | 42.4 | 43.1 | 1.0076 | -2.7e-05 |
| 0.2 | 0.95 | 2.10 | 0.171 | 0 | 0 | 0 | 1.0000 | 2.9e-05 |
| 0.2 | 0.91 | 2.02 | 0.151 | 0 | 0 | 0 | 1.0000 | 2.8e-05 |
| 0.2 | 0.90 | 2.00 | 0.146 | 0 | 0 | 0 | 1.0000 | 2.7e-05 |
| 0.2 | 0.89 | 1.98 | 0.141 | 16.5 | 16.5 | 18.8 | 1.0006 | 2.1e-05 |
| 0.2 | 0.85 | 1.90 | 0.123 | 65.6 | 65.6 | 65.6 | 1.0123 | 5.1e-05 |
| 0.700 | 0.700 | 2.10 | 0.240 | 0 | 0 | 0 | 1.0000 | 5.1e-05 |
| 0.673 | 0.673 | 2.02 | 0.206 | 0 | 0 | 0 | 1.0000 | 4.1e-05 |
| 0.667 | 0.667 | 2.00 | 0.198 | 0 | 0 | 0 | 1.0000 | 3.8e-05 |
| 0.660 | 0.660 | 1.98 | 0.190 | 8.8 | 8.8 | 9.4 | 1.0003 | 4.0e-05 |
| 0.633 | 0.633 | 1.90 | 0.161 | 40.9 | 40.9 | 38.4 | 1.0073 | -7.6e-06 |

### Interpretation

- **The narrowest tip relative to the root gave the most distant peak in
  both groups below the threshold.** For `r_b = 0.2`, FEM placed the peak
  65.6 mm from the clamp at `r_b + 2 r_h = 1.90` and 18.8 mm away at 1.98.
  The analytical solution gives the same ordering (65.6 and 16.5 mm).
- The effect is **nonmonotonic**. At 1.90, reducing `r_b` from 1.0 to 0.5
  moved the FEM peak closer to the clamp (54.4 to 43.1 mm). Reducing it
  further to 0.2 moved the peak farther out (65.6 mm). Holding the sum
  fixed means that a narrower tip is also taller. The initial fractional
  rate of decrease of `S = b h² / 6` is the same for all five beams in a
  group, but farther along the span their rates differ. For `r_b = 0.2`,
  the section modulus continued to decrease faster in percentage terms
  than the bending moment over the longest distance in each group below 2.
- For all five cases with `r_b + 2 r_h = 1.98`, the analytical peak lies
  8.8–16.5 mm from the clamp and exceeds root stress by less than 0.1%.
  Crossing the boundary can shift the location with little change in magnitude.
- Two beams have nearly equal tip-to-root inertia ratios (both round to
  0.171). The peak stays at the clamp for `r_b = 0.2, r_h = 0.95` and moves
  to 42.4 mm for `r_b = 0.5, r_h = 0.70`. The section modulus depends on
  both inertia and the extreme fiber distance, `S = I / (h/2)`.
- The threshold assumes a rectangular section, linear taper and a tip load.
  Changing the loading or section can change how moment or section modulus
  varies along the span.
