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

### How taper changes deflection and stress

![Deflection and bending stress along four equal-volume cantilevers. Only the beam with r = 0.25 reaches peak stress away from the clamp.](../../figures/06_tapered_beam/beam_profiles.png)

Each color represents the same tip-to-root height ratio $r$ in both panels.
As $r$ decreases from 1 to 0.25, the root gets taller and the tip gets
thinner. Across these four designs, both tip deflection and peak stress
decrease. The upper panel labels each tip deflection in µm. The dots in
the lower panel mark where each beam reaches its largest stress magnitude.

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

**Why the stress curves meet at midspan.** The dashed line marks 150 mm from the
clamp. Each linear taper has its mean height of 25 mm there. All four beams
also have the same width and bending moment (1.5 N·m), so their outer-fiber
stress magnitudes all equal 0.72 MPa. Their deflections still range from
5.73 to 15.43 µm because displacement at a point depends on the curvature
accumulated between the clamp and that point.

**Why peak stress can move away from the clamp.** For constant width $w$,
the bending moment falls with distance $x$ from the clamp, while tapering
reduces the section modulus $w h(x)^2/6$. Stress rises wherever the section
modulus falls faster in percentage terms than the moment.

With $t=x/L$ and $r$ the tip-to-root height ratio, the stress magnitude
relative to its value at the clamp is

$$
\frac{\sigma(t)}{\sigma(0)} = \frac{1-t}{[1-(1-r)t]^2}.
$$

The slope of this ratio at the clamp is $1-2r$. At $r=0.5$ the curve
starts flat and then falls, so the maximum is still at the clamp.
For $r<0.5$ the curve rises initially and reaches its maximum at
$x/L=(1-2r)/(1-r)$. For $r=0.25$ this gives $x/L=2/3$, or 200 mm.
The peak moves into the span even though its magnitude is lower than for
the uniform beam.

### FEM convergence

![As the mesh doubles from 1 to 64 elements, tip deflection error approaches the fourth-order reference slope. Stress error at 200 mm falls less regularly.](../../figures/06_tapered_beam/fem_convergence.png)

For the steepest taper ($r=0.25$), each step to the right doubles the
number of elements $N$. The reference values are 30.43237 µm for tip
deflection and 0.750 MPa for bending stress at $x=200$ mm, where the
analytical stress peaks. Every mesh is evaluated at that same position.
This comparison leaves the FEM peak location untested.

Both axes are logarithmic. The plot shows absolute relative error as a
percentage, $e_N=100\lvert y_{\mathrm{FEM}}/y_{\mathrm{ref}}-1\rvert$.
The dashed line shows how steeply the error would fall if it scaled as
$N^{-4}$. Its vertical position is arbitrary. With fourth-order convergence,
doubling the element count divides the error by $2^4=16$.

| Elements | Tip error | Tip order | Stress error at 200 mm | Stress order |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.859% | — | 8.26% | — |
| 2 | 0.683% | 0.33 | 4.7% | 0.81 |
| 4 | 0.196% | 1.80 | 0.0284% | 7.37 |
| 8 | 0.0237% | 3.05 | 0.0198% | 0.52 |
| 16 | 0.00186% | 3.67 | 0.000713% | 4.80 |
| 32 | 0.000124% | 3.91 | 0.000188% | 1.93 |
| 64 | 0.00000788% | 3.97 | 0.0000170% | 3.47 |

Each observed order $p=\log_2(e_{N/2}/e_N)$ uses the unrounded errors
for that row and the preceding mesh. From 32 to 64 elements, the tip
error fell by a factor of 15.71, giving $p=3.97$. The trend on the finer
meshes supports fourth-order convergence for tip deflection.

Stress error also fell with every refinement, but its rate varied.
The cubic Hermite displacement gives only linear curvature within each
element. The evaluation point also alternates between one-third and
two-thirds of the way through its element as the mesh doubles. A single
large drop in stress error, such as the one from two to four elements,
does not establish a consistent order of convergence.

Regenerate both figures from the repository root with
`python -m experiments.06_tapered_beam.plot`.

## Limitations

Euler–Bernoulli theory assumes a slender beam with a slowly changing section. A
steep taper also tilts the top and bottom surfaces, which changes the stress
distribution near them, and the model ignores shear deformation.
