# Near-uniform taper

Do the tapered-beam calculations reduce to the uniform-beam results as the
taper vanishes, for every cross-section type?

## Method

Follow the [setup instructions](../../README.md#experiments) and run this
command from the project root.

```sh
python -m experiments.07_near_uniform_taper.experiment
```

Each cantilever is 300 mm long with a 10 N tip load and E = 70 GPa, using the
sections from [experiment 04](../04_cross_section_fem_check/README.md). Every
section is solved as a uniform `Beam` and as a `TaperedBeam` with the same root
section and a tip section with every dimension scaled by 1 - ε, for
ε = 1e-3, 1e-6, 1e-9 and 1e-12. Each tapered result is compared with the
uniform result from the same method, analytical or FEM with 16 elements.

## Prediction

Scaling every dimension by s scales I by s⁴, so along the span
I(t) = I₀ (1 - ε t)⁴ ≈ I₀ (1 - 4 ε t) with t = x / L. Weighting that change by
the tip-deflection integrand (1 - t)² gives a relative increase of

4 ε ∫ t (1 - t)² dt / ∫ (1 - t)² dt = ε,

so the tip deflection change divided by ε should be 1 for every section.

c scales by s, so c / I grows as (1 - ε t)⁻³, much slower than the moment falls.
The peak stress therefore stays at the root, where the section is unchanged, so
the analytical peak stress should not change at all.

## Results

Tip deflection change ÷ ε, analytical / FEM:

| Section | Tip (µm) | ε = 1e-3 | ε = 1e-6 | ε = 1e-9 | ε = 1e-12 |
| --- | ---: | --- | --- | --- | --- |
| Rectangle | 20.09 | 1.0010 / 1.0010 | 1.0000 / 1.0000 | 1.0000 / 0.9950 | 0.9996 / 5.6901 |
| Circle | 70.37 | 1.0010 / 1.0010 | 1.0000 / 1.0000 | 1.0000 / 0.9991 | 1.0003 / -5.8168 |
| Hollow circle | 16.50 | 1.0010 / 1.0010 | 1.0000 / 1.0000 | 1.0000 / 0.9973 | 0.9992 / -6.6669 |
| Hollow rectangle | 13.57 | 1.0010 / 1.0010 | 1.0000 / 1.0000 | 1.0000 / 0.9989 | 1.0001 / 3.6875 |
| I-beam | 10.25 | 1.0010 / 1.0010 | 1.0000 / 1.0000 | 1.0000 / 1.0075 | 1.0001 / 7.4212 |
| C-channel | 10.25 | 1.0010 / 1.0010 | 1.0000 / 1.0000 | 1.0000 / 1.0075 | 1.0001 / 7.4212 |
| T-section | 22.83 | 1.0010 / 1.0010 | 1.0000 / 1.0000 | 1.0000 / 1.0067 | 0.9999 / 2.8848 |
| L-section | 22.83 | 1.0010 / 1.0010 | 1.0000 / 1.0000 | 1.0000 / 1.0036 | 1.0001 / 4.4460 |
| U-channel | 16.60 | 1.0010 / 1.0010 | 1.0000 / 1.0000 | 1.0000 / 1.0043 | 1.0003 / 1.0965 |

Peak stress relative change, analytical / FEM, is the same for every section
to two significant figures except at the smallest tapers:

| ε | Analytical | FEM |
| --- | ---: | ---: |
| 1e-3 | 0 | 2.6e-6 |
| 1e-6 | 0 | 2.6e-9 |
| 1e-9 | 0 | up to 1.0e-11 |
| 1e-12 | 0 | up to 9.2e-12 |

- Tip deflection: both methods give a change of ε for every section down to
  ε = 1e-6. The extra 0.001 at ε = 1e-3 is the second-order term.
- The analytical calculation stays within 0.1% of ε even at 1e-12, so the
  tapered integral reduces smoothly to the uniform result.
- FEM rounding error is about 1e-14 of the tip deflection, so it blurs the
  1e-9 change by under 1% and swamps the 1e-12 change.
- The analytical peak stress is unchanged, as predicted. FEM stress changes by
  about 0.0026 ε because a varying EI makes the Hermite solution inexact, and
  that error vanishes with the taper.
