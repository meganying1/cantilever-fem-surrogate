# Taper threshold for peak stress

At what taper does the peak bending stress of a tapered rectangular cantilever
leave the root?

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
641 evenly spaced stress samples.

## Prediction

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
  `2 r_h < 1`. Halving the height quarters the section modulus, exactly
  cancelling the halved moment at the tip, so the height must fall faster than
  that.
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

- The peak leaves the root in exactly the rows with `r_b + 2 r_h < 2`, for both
  the analytical and the FEM results. On the boundary it stays at the root.
- The analytical peak locations match the zero of Q to the precision shown.
- Just past the boundary the peak moves only 9 to 17 mm and rises by less than
  0.1%, so the transition is gradual rather than a jump.
- The inertia ratio alone doesn't decide the outcome. `I tip / root = 0.171`
  keeps the peak at the root for `r_b = 0.2, r_h = 0.95` but moves it to 42 mm
  for `r_b = 0.5, r_h = 0.70`. Stress depends on `I / y`, and y depends only on
  height.
- With equal ratios, the peak stays at the root down to `r = 2/3` and leaves it
  below.
- FEM peak locations can differ by up to 2.5 mm near the boundary. There the
  stress curve is so flat that the FEM stress error of about 5e-5 is comparable
  to the rise in stress.
