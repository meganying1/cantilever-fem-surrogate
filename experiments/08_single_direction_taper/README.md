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

![Stress profiles for seven sections. Width taper peaks at the clamp in every case. Height taper moves the peak inward in four cases.](../../figures/08_single_direction_taper/stress_profiles.png)

Each panel shows the first 150 mm of a 300 mm beam. The markers identify
the largest analytical stress magnitude found over the entire span. An
orange dot inside a blue square means both tapers peak at the clamp.
The dotted line marks 100% of each section's own root stress magnitude.
The table gives signed stresses in MPa, with tension positive.

- **Top row.** Height taper moves the peak 88.6–102.3 mm from the clamp.
  The increase over root stress is 4.17% for the rectangle, 4.23% for
  both the T and L sections, and 2.74% for the U-channel.
- **Bottom row.** Both taper directions keep the peak at the clamp for
  the hollow rectangle, I-beam and C-channel.

The root moment and root geometry stay fixed for each section, so the
root stress equals that of the corresponding uniform beam in all 14 cases.
Along the beam, stress magnitude is $|M|/S$, where $S=I/c$ is the section
modulus and $c$ is the distance to the farthest fiber. Stress rises when
the section modulus falls proportionally faster than the moment.

For example, 100 mm from the clamp, the bending moment is 66.7% of its
root value. With height taper, the solid rectangle retains 64.0% of its
root section modulus, so stress rises to 104.2% of root stress. The
I-beam retains 73.8%, so stress falls to 90.3%. These results apply to
the dimensions and taper ratio tested here.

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

The FEM columns report signed relative differences at the root and at the
analytical peak location. All are below 6e-5 in magnitude. The FEM check
does not independently locate the maximum.

Regenerate from the repository root with `python -m experiments.08_single_direction_taper.plot`.
