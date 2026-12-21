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
With 4 equal elements, compare signed top-fiber stress (positive in tension)
at each element's start node, midpoint and two Gauss points. The figure also
shows the end node. Then refine from 2 to 64 elements and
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

Define signed stress error as FEM minus analytical stress. Dividing it by
the predicted nodal error magnitude `(w h² / 12) · y / I` gives the
dimensionless prediction `−6 ξ² + 6 ξ − 1`.

| Point in element | ξ | Normalized error |
| --- | ---: | ---: |
| Node | 0 or 1 | −1 |
| Gauss points | 1/2 ∓ 1/(2√3) | 0 |
| Midpoint | 1/2 | +0.5 |

With constant load intensity, uniform cross section and equal element
lengths, I expect this pattern to repeat in every element. The nodal
stress error scales as h², so it should fall 4× each time the element
count doubles. I expect nodal deflections to remain exact, as in
[experiment 10](../10_distributed_load/README.md).

## Results

### Stress within each element

![Top-fiber stress in element 4 and the identical signed error pattern in all four elements. FEM stress is low near the nodes, high near the midpoint and agrees with theory at both Gauss points.](../../figures/11_distributed_load_fem_error/element_stress_error.png)

The upper panel shows element 4, the last 75 mm of the beam, from 225 mm to the free
tip at 300 mm. Here the gap between the linear FEM stress and the quadratic
analytical stress is especially visible. Purple shading marks where FEM
predicts a lower signed stress and green marks where it predicts a higher one.

The lower panel shows the signed error in kPa for elements 1 through 4
at the same local positions ξ. The blue curve is the
prediction above multiplied by the nodal error magnitude of 2.930 kPa.
At each sampled position the four FEM results coincide to plotting
precision, so each orange ring represents all four elements.

| Position | Normalized error | Signed error (kPa) |
| --- | ---: | ---: |
| Either node | −1.0000 | −2.930 |
| Either Gauss point | 0.0000 | 0.000 |
| Midpoint | +0.5000 | +1.465 |

The free tip has zero bending moment, so its analytical stress is zero.
FEM gives −2.930 kPa there. The cubic Hermite element represents displacement
and slope at its nodes, but recovers stress from the second derivative of
its cubic displacement. The resulting straight line crosses below zero
near the tip. The apparent compression is a numerical error. Exact nodal
displacements can coexist with inaccurate curvature.

For this uniform beam, stress agrees with the analytical solution at both
Gauss points to numerical precision. Those points lie inside each element.
Their stresses cannot directly replace the clamp stress at the start of the
first element. Refining the mesh reduces the clamp error.

### Clamp stress under mesh refinement

![Clamp stress errors on separate logarithmic scales. Distributed-load results follow the inverse-square prediction. Tip-load errors remain below 2 × 10⁻¹⁰.](../../figures/11_distributed_load_fem_error/mesh_convergence.png)

Both panels use logarithmic axes. Each step to the right doubles the element
count. **The vertical scales differ** so the convergence trend and the much
smaller roundoff errors are both visible. Compare the tick values when
judging error magnitudes across panels. Each error is the absolute difference
between FEM and analytical clamp stress divided by the analytical clamp
stress for that load. The reference stresses are
281.25 kPa for the distributed load and 562.5 kPa for the tip load.

**Distributed load.** Dividing the nodal error magnitude by the analytical
clamp stress cancels the load intensity and section properties. With
`h = L/N`, the predicted relative error is
`(w h² y / (12 I)) / (w L² y / (2 I)) = 1 / (6 N²)`.
The blue FEM circles lie on this theoretical line to plotting precision.
Doubling the element count reduces the error by a factor of four, consistent
with second-order convergence. The signed errors below show that FEM
underestimates the clamp stress. The shortfall falls from 4.17% at two
elements to 0.065% at 16 elements.

**Tip load.** The exact displacement is cubic for this uniform beam. The
Hermite element can represent that solution exactly in exact arithmetic.
The orange squares show numerical roundoff. For all six meshes, the absolute
relative error stays below 2 × 10⁻¹⁰. The fluctuations, including the dip
from 16 to 32 elements, do not establish a convergence rate. At 64 elements the absolute relative
errors are 4.07 × 10⁻⁵ for the distributed load and 1.91 × 10⁻¹⁰ for the
tip load.

The table retains the signs of the errors. “Error / prediction” divides the
signed distributed-load error by the predicted positive magnitude, so
agreement gives −1. The last column uses Pa for the much smaller tip-load errors.

| Elements | Wall error (kPa) | Error / prediction | Relative to wall stress | Drop per doubling | Tip-load wall error (Pa) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | −11.72 | −1.000000 | −4.2e-2 | — | −9.3e-10 |
| 4 | −2.930 | −1.000000 | −1.0e-2 | 4.000 | 1.2e-8 |
| 8 | −0.732 | −1.000000 | −2.6e-3 | 4.000 | −1.3e-7 |
| 16 | −0.183 | −1.000000 | −6.5e-4 | 4.000 | −1.8e-6 |
| 32 | −0.0458 | −1.000000 | −1.6e-4 | 4.000 | −7.0e-7 |
| 64 | −0.0114 | −1.000004 | −4.1e-5 | 4.000 | −1.1e-4 |

Regenerate from the repository root with `python -m experiments.11_distributed_load_fem_error.plot`.
