# Equal-area cross sections

With the same amount of material, which section shape gives the stiffest and
strongest cantilever?

## Method

Follow the [setup instructions](../../README.md#experiments) and run this
command from the project root.

```sh
python -m experiments.05_equal_area_sections.experiment
```

Each cantilever is 300 mm long with a 10 N tip load and E = 70 GPa. Every
section has a 480 mm² area, a 40 mm height and 4 mm walls, and its width is
solved from the area. A solid circle can't match both area and height, so it
uses a 24.7 mm diameter. Results use the closed-form solver, which
[experiment 04](../04_cross_section_fem_check/README.md) checks against FEM.

## Prediction

Bending stiffness grows with the square of a fiber's distance from the neutral
axis, so sections that put material far from it, such as the I-beam, should
deflect least. Peak stress also depends on c, so sections with an off-center
neutral axis should rank worse for strength than for stiffness.

## Results

Sorted by tip deflection:

| Section | Width (mm) | I (cm⁴) | Tip (µm) | Peak root stress (MPa) | Tip vs rectangle | \|Stress\| vs rectangle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| I-beam | 44 | 12.54 | 10.25 | +0.478 | 0.51 | 0.51 |
| C-channel | 44 | 12.54 | 10.25 | +0.478 | 0.51 | 0.51 |
| Hollow rectangle | 28 | 9.47 | 13.57 | +0.633 | 0.68 | 0.68 |
| Hollow circle | 40 outer, 31.45 inner | 7.77 | 16.55 | +0.773 | 0.82 | 0.82 |
| U-channel | 48 | 7.74 | 16.60 | +1.007 | 0.83 | 1.07 |
| Rectangle | 12 | 6.40 | 20.09 | +0.937 | 1.00 | 1.00 |
| L-section | 84 | 5.63 | 22.83 | +1.705 | 1.14 | 1.82 |
| T-section | 84 | 5.63 | 22.83 | −1.705 | 1.14 | 1.82 |
| Circle | 24.72 diameter | 1.83 | 70.12 | +2.023 | 3.49 | 2.16 |

- The I-beam and C-channel deflect about half as much as the rectangle and
  have about half its peak stress.
- The U-channel is about as stiff as the hollow circle but has 30% higher peak
  stress, because its neutral axis is 26 mm below the top instead of 20 mm.
  It's the only section that is stiffer than the rectangle but more highly
  stressed.
- The T and L are made of the same rectangles mirrored top to bottom, so I and
  the stress magnitude match. The T peaks in compression at the bottom of the
  web, and the L in tension at the top of its leg.
- The solid circle is worst on both counts because it is also the shortest.

## Limitations

These results use a 1D Euler–Bernoulli model. The C-channel and L-section would
twist or bend sideways under a vertical load unless braced, so their real
deflection and stress would be higher. The model also ignores local buckling of
thin walls and shear deformation.
