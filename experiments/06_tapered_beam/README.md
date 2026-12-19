# Tapered beam

With the same amount of material, how does tapering a cantilever change its tip
deflection and peak bending stress?

## Method

Follow the [setup instructions](../../README.md#experiments) and run this
command from the project root.

```sh
python -m experiments.06_tapered_beam.experiment
```

Each cantilever is 300 mm long with a 10 N tip load and E = 70 GPa. The
rectangular section is 20 mm wide, and its height tapers linearly from the wall
to the tip. Every beam has a mean height of 25 mm, so all have the same volume.
Tip deflection comes from integrating curvature numerically, and the peak stress
location from a sampled search refined with `minimize_scalar`. FEM uses 16
cubic Hermite elements, with EI evaluated at each quadrature point. The
convergence table is for the steepest taper.

## Prediction

Tapering moves material toward the wall, where the moment is largest, so tip
deflection should fall as the taper steepens.

With tip-to-root height ratio r, b = 1 - r and t = x / L, stress is proportional
to (1 - t) / (1 - b t)². Setting its derivative to zero gives a peak at
t = (2b - 1) / b. The peak therefore stays at the wall until the tip is less
than half the root height (r < 0.5), then moves toward the tip.

Cubic Hermite elements are no longer exact once EI varies along the span, so FEM
should converge to the integrated result rather than match it exactly.

## Results

| Tip/root height | Root h (mm) | Tip h (mm) | Tip (µm) | Wall stress (MPa) | Peak stress (MPa) | Peak x (mm) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.00 (uniform) | 25.0 | 25.0 | 49.37 | 1.440 | 1.440 | 0 |
| 0.75 | 28.6 | 21.4 | 40.85 | 1.102 | 1.102 | 0 |
| 0.50 | 33.3 | 16.7 | 34.07 | 0.810 | 0.810 | 0 |
| 0.25 | 40.0 | 10.0 | 30.43 | 0.562 | 0.750 | 200 |

- The steepest taper deflects 38% less than the uniform beam with the same
  volume.
- At r = 0.25, the peak stress is 200 mm from the wall, matching the predicted
  t = 2/3. It is 33% higher than the wall stress but still about half the
  uniform beam's.
- FEM with 16 elements matches the integrated tip deflections to the two decimal
  places shown.

| Elements | Tip relative error | Peak stress relative error |
| ---: | ---: | ---: |
| 1 | 8.6e-03 | 8.3e-02 |
| 4 | 2.0e-03 | 2.8e-04 |
| 16 | 1.9e-05 | 7.1e-06 |
| 64 | 7.9e-08 | 1.7e-07 |

The tip error falls about 16 times per doubling of the element count once the
mesh resolves the taper. Stress comes from u″, which is only linear within each
element, so it converges less regularly.

## Limitations

Euler–Bernoulli theory assumes a slender beam with a slowly changing section. A
steep taper also tilts the top and bottom surfaces, which changes the stress
distribution near them, and the model ignores shear deformation.
