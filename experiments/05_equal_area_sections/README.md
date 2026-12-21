# Equal-area cross sections

With the same amount of material, which sections minimize tip deflection
and which minimize peak bending stress?

## Method

Follow the [setup instructions](../../README.md#experiments) and run this
command from the project root.

```sh
python -m experiments.05_equal_area_sections.experiment
```

Each cantilever is 300 mm long with a downward 10 N tip load and E = 70 GPa.
All sections have an area of 480 mm². The noncircular sections are 40 mm
high, with 4 mm walls, webs or flanges where applicable. Their widths follow
from the area constraint. The hollow circle has a 40 mm outer diameter and
a calculated wall thickness of 4.28 mm. The solid circle has a diameter of
24.72 mm. Results use the analytical solver, which
[experiment 04](../04_cross_section_fem_check/README.md) checks against FEM.

## Prediction

I expect moving material farther from the neutral axis to increase the
second moment of area $I$ and reduce tip deflection. Sections like the
I-beam should deflect least. Peak stress could increase or decrease because
redistributing material can also change the distance $c$ from the neutral
axis to the farthest top or bottom fiber.

## Results

The table is sorted by tip deflection. Positive stress indicates tension
and negative stress indicates compression.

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
- The solid circle has the smallest section depth and the lowest $I$.
  It has the largest deflection and peak stress magnitude in this comparison.

![Deflection and peak stress ratios differ for the U-channel, L-section, T-section and solid circle](../../figures/05_equal_area_sections/cross_section_comparison.png)

Both panels use the same scale. A ratio below 1 means less deflection or
lower peak stress magnitude than the solid rectangle. The dashed orange
lines mark the neutral axes.

**Shaded rows show where the two ratios differ.** For a uniform cantilever
with a tip load, deflection varies with $1/I$ and peak stress magnitude
varies with $c/I$ when load, span and modulus are fixed. Dividing each
response by its value for the rectangle gives

$$
R_{\sigma} = R_{\delta} \frac{c}{c_{\mathrm{rect}}}, \qquad c_{\mathrm{rect}} = 20\ \mathrm{mm}.
$$

The ratios match when $c$ is 20 mm. The U, L and T sections have a larger
$c$, so their stress ratios exceed their deflection ratios. The solid
circle shows the reverse. Its neutral axis is centered, but its smaller
diameter puts the outer fiber only 12.36 mm from that axis.

Regenerate from the repository root with `python -m experiments.05_equal_area_sections.plot`.

## Limitations

These results use a 1D Euler–Bernoulli model. Depending on the load position
and bracing, the C-channel or L-section may also twist or bend sideways.
The model omits those effects, shear deformation and local buckling. Peak
elastic bending stress alone cannot establish the failure load.
