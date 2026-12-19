# Cross-section FEM check

Does the finite element solver match the analytical tip deflection and peak
bending stress for every cross-section type?

## Method

Follow the [setup instructions](../../README.md#experiments) and run this
command from the project root.

```sh
python -m experiments.04_cross_section_fem_check.experiment
```

Each cantilever is 300 mm long with a 10 N tip load and E = 70 GPa. The
sections all have a 480 mm² area, a 40 mm height and 4 mm walls. The solid
circle can't match both, so it uses a 24.7 mm diameter. Solve with four cubic
Hermite elements and compare tip deflection and peak stress at the root and at
L/3, which lies inside an element rather than on a node.

## Prediction

The deflection under a tip load is cubic in x, which cubic Hermite elements
represent exactly. Section shape only changes I and the neutral axis distance
c, so FEM should match the analytical results to floating-point precision for every
section.

## Results

| Section | c (mm) | I (cm⁴) | FEM tip (µm) | FEM root stress (MPa) | Max relative difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rectangle | 20.0 | 6.40 | 20.09 | +0.938 | 1.4e-14 |
| Circle | 12.3 | 1.83 | 70.37 | +2.028 | 1.3e-14 |
| Hollow circle | 20.0 | 7.79 | 16.50 | +0.770 | 2.0e-14 |
| Hollow rectangle | 20.0 | 9.47 | 13.57 | +0.633 | 6.4e-15 |
| I-beam | 20.0 | 12.54 | 10.25 | +0.478 | 2.1e-14 |
| C-channel | 20.0 | 12.54 | 10.25 | +0.478 | 2.1e-14 |
| T-section | 8.0 | 5.63 | 22.83 | −1.705 | 4.7e-14 |
| L-section | 32.0 | 5.63 | 22.83 | +1.705 | 3.3e-14 |
| U-channel | 26.0 | 7.74 | 16.60 | +1.007 | 2.8e-14 |

`c` is measured down from the top. Every section agrees to within `4.7e-14`,
consistent with floating-point rounding. The T-section's peak stress is
compressive because its bottom fiber is farthest from the neutral axis.

## Limitations

This agreement only checks the FEM discretization. Both methods use the same 1D
Euler–Bernoulli model, so neither captures:

- twisting or sideways bending of the C-channel and L-section under a vertical
  load, which needs bracing or a load through the shear center,
- local buckling of thin flanges and walls, or
- shear deformation, which matters for short, deep beams.

Shell or 3D FEM would be needed to see these effects.
