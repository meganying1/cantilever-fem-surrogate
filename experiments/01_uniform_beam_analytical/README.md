# Keeping tip deflection constant as span increases

Can a 360 mm cantilever match the tip deflection of a 300 mm cantilever
under the same load? Compare tip deflection, root stress and material volume.

## Method

Follow the [setup and run instructions](../../README.md#uniform-beam-experiment).
Each beam has a uniform rectangular section, a fixed support at one end,
and a downward 10 N point load at the free end. Hold width at 100 mm and
Young's modulus at 70 GPa. Use linear Euler–Bernoulli bending and neglect
self-weight. Record tip displacement, top-fiber stress at the fixed end,
and volume as a proxy for mass at constant density.

## Prediction

At fixed width, load and modulus, tip deflection scales with (length / height)³.
Increasing only length by 20% should multiply displacement by 1.2³ = 1.728.
Increasing height by the same percentage should restore the original ratio.

## Analytical results

| Design | Length (mm) | Height (mm) | Tip (mm) | Root stress (MPa) | Volume (cm³) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 300 | 10 | 0.154286 | 1.80 | 300 |
| A | 360 | 10 | 0.266606 | 2.16 | 360 |
| B | 360 | 12 | 0.154286 | 1.50 | 432 |

B matches the original tip deflection. It uses 20% more
material than A and 44% more than the original. Its root stress is 16.7%
below the original. These calculations establish a baseline for comparing
future tapered designs under the same load and span.
