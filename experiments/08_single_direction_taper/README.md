# Single-direction taper

When a beam tapers in only width or only height, does the peak bending stress
stay at the root?

## Method

Follow the [setup instructions](../../README.md#experiments) and run this
command from the project root.

```sh
python -m experiments.08_single_direction_taper.experiment
```

Each cantilever is 300 mm long with a 10 N tip load and E = 70 GPa, using the
non-circular sections from
[experiment 04](../04_cross_section_fem_check/README.md). Circles are left out
because their width and height can't change separately. Each section tapers to
0.4 times its root value in either its overall width (flange width for I, C and
T sections) or its height. Wall and flange thicknesses stay fixed. Stresses are
compared with the uniform beam's root stress, and FEM uses 32 elements.

## Prediction

- **Root stress:** the root moment is F L from statics and the root section is
  unchanged, so root stress should match the uniform beam for any taper.
- **Width-only taper:** width doesn't change c for symmetric sections, and I
  falls more slowly than the moment, so the peak should stay at the root.
- **Height-only taper:** for a solid rectangle, stress is proportional to
  (1 - t) / (1 - b t)² with b = 0.6, which peaks at t = (2b - 1) / b = 1/3.
  For thin-walled I, C and box sections, I grows roughly as h², so c / I goes as
  1 / h and the peak should stay at the root.

## Results

| Section | Taper | Root stress (MPa) | FEM root vs uniform | Peak stress (MPa) | Peak x (mm) | FEM peak vs analytical |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Rectangle | width | +0.937 | 4.0e-05 | +0.937 | 0 | 4.0e-05 |
| Rectangle | height | +0.937 | -5.8e-05 | +0.977 | 100.0 | 1.7e-07 |
| Hollow rectangle | width | +0.633 | 4.1e-05 | +0.633 | 0 | 4.1e-05 |
| Hollow rectangle | height | +0.633 | -1.6e-05 | +0.633 | 0 | -1.6e-05 |
| I-beam | width | +0.478 | 4.1e-05 | +0.478 | 0 | 4.1e-05 |
| I-beam | height | +0.478 | -2.9e-06 | +0.478 | 0 | -2.9e-06 |
| C-channel | width | +0.478 | 4.1e-05 | +0.478 | 0 | 4.1e-05 |
| C-channel | height | +0.478 | -2.9e-06 | +0.478 | 0 | -2.9e-06 |
| T-section | width | -1.705 | 1.0e-05 | -1.705 | 0 | 1.0e-05 |
| T-section | height | -1.705 | -5.5e-05 | -1.777 | 102.3 | -2.4e-06 |
| L-section | width | +1.705 | 1.0e-05 | +1.705 | 0 | 1.0e-05 |
| L-section | height | +1.705 | -5.5e-05 | +1.777 | 102.3 | -2.4e-06 |
| U-channel | width | +1.007 | 2.0e-05 | +1.007 | 0 | 2.0e-05 |
| U-channel | height | +1.007 | -4.1e-05 | +1.035 | 88.6 | -1.1e-07 |

- The analytical root stress matches the uniform beam exactly for every taper.
- A width-only taper keeps the peak at the root for every section.
- A height-only taper moves the peak to 100 mm for the solid rectangle, as
  predicted, and to about 90 to 100 mm for the T, L and U sections, whose solid
  web or leg behaves like a rectangle. The peak rises by 3 to 4%.
- The thin-walled I, C and box sections keep the peak at the root even with a
  height taper.
- FEM matches to within 6e-5. Its error is largest at the root, where u″ is
  extrapolated from the first element.
