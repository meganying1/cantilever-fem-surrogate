# FEM stress error under a distributed load

Where along each element is FEM bending stress wrong under a distributed load,
and how fast does the error shrink as the mesh is refined?

## Method

Follow the [setup instructions](../../README.md#experiments) and run this
command from the project root.

```sh
python -m experiments.11_distributed_load_fem_error.experiment
```

Use the beam from [experiment 10](../10_distributed_load/README.md): 300 mm
long, 20 × 40 mm rectangle, E = 70 GPa, carrying w = 33.3 N/m (10 N in total).
With 4 elements, compare FEM and analytical stress at each element's start
node, midpoint and two Gauss points. Then refine from 2 to 64 elements and
track the wall stress error, alongside the same error under a 10 N tip load.

## Prediction

Under a tip load the exact moment F (L − x) is linear, and so is the curvature
u″ of a cubic Hermite element, so FEM stress is exact.

Under a distributed load the exact moment w (L − x)² / 2 is quadratic, but
EI u″ is still linear in each element. In 1D, Galerkin makes the FEM moment the
least-squares linear fit to the exact moment on each element. With s the
position inside an element of length h and ξ = s / h, the part of the parabola
a line can't fit is

M_exact − M_FEM = (w / 2) (s² − h s + h² / 6).

Dividing the stress error by w h² / 12 · y / I gives −6 ξ² + 6 ξ − 1:

| Point in element | ξ | Normalized error |
| --- | ---: | ---: |
| Node | 0 or 1 | −1 |
| Gauss points | 1/2 ∓ 1/(2√3) | 0 |
| Midpoint | 1/2 | +0.5 |

Because w is constant, the error is the same in every element. It scales as h²,
so it should fall 4× each time the element count doubles. Nodal deflections
stay exact ([experiment 10](../10_distributed_load/README.md)), so only stress
is affected.

## Results

With 4 elements the scale w h² / 12 · y / I is 2.93 kPa, and every element
gives the predicted pattern:

| Element | Node | Gauss 1 | Midpoint | Gauss 2 |
| --- | ---: | ---: | ---: | ---: |
| 1–4 | −1.0000 | 0.0000 | 0.5000 | 0.0000 |

| Elements | Wall error (kPa) | Error / prediction | Relative to wall stress | Drop per doubling | Tip-load wall error (Pa) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | −11.72 | −1.000000 | −4.2e-2 | — | −9.3e-10 |
| 4 | −2.930 | −1.000000 | −1.0e-2 | 4.000 | 1.2e-8 |
| 8 | −0.732 | −1.000000 | −2.6e-3 | 4.000 | −1.3e-7 |
| 16 | −0.183 | −1.000000 | −6.5e-4 | 4.000 | −1.8e-6 |
| 32 | −0.0458 | −1.000000 | −1.6e-4 | 4.000 | −7.0e-7 |
| 64 | −0.0114 | −1.000004 | −4.1e-5 | 4.000 | −1.1e-4 |

- The error matches −6 ξ² + 6 ξ − 1 at every sampled point, so FEM
  underestimates stress at the nodes, overestimates it at midpoints, and is
  exact at the Gauss points.
- The wall error falls exactly 4× per doubling. FEM underestimates the wall
  stress by 4% with 2 elements and 0.07% with 16.
- Tip-load stress has no discretization error. Its rounding error grows with
  the element count but stays below 2e-10 of the 562.5 kPa wall stress; that
  rounding also shows as the 4e-6 in the 64-element error / prediction column.
- Nodes are where stress is usually reported, and at the wall that is also
  where it peaks. A coarse mesh under a distributed load therefore reads the
  peak stress slightly low; sampling at Gauss points or refining the mesh fixes
  it.
