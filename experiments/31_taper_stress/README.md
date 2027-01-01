# Can a surrogate predict peak stress when the peak leaves the clamp?

## Prediction

I expect **B → A → C** from lowest to highest peak stress MAE for
both interpolation and extrapolation.

The scaled network (B) only has to learn the effect of taper. The direct
network (A) also has to learn how stress scales with length. I expect
both networks to fit the curve below $r=0.5$ more closely than the
piecewise regression (C), which has only one coefficient to adjust.
Even within the training range, I expect C's errors below 0.5 to outweigh
its advantage on beams where the peak stays at the clamp.

## What the models learn

Apply a 10 N downward tip force to a 20 mm wide rectangular cantilever
with a 20 mm root height and Young's modulus of 70 GPa. Height tapers
linearly to a fraction $r$ of its root value. Predict the maximum absolute
extreme-fiber bending stress along the span. The clamp stress magnitude is
$S=6|F|L/(b h_{root}^2)$. Let $g=|\sigma|_{max}/S$.

| Model | Inputs | Target or fitted relationship |
| --- | --- | --- |
| A · Direct NN | $\ln L$, $\ln r$ | Log peak stress in Pa |
| B · Scaled NN | $\ln r$ | $\ln g$ |
| C · Piecewise regression | $r$ | $\ln \hat g=w[\max(0,\ln(0.5/r))]^2$ |

B and C multiply their predicted factor by $S$ to recover stress.
A matches the original length-and-taper network from
[Experiment 26](../26_fem_surrogate/README.md), and B matches the taper-only
(length-scaled) network from
[Experiment 27](../27_taper_generalization/README.md).
C fits one coefficient by least squares in log space. It enforces a
flat branch at and above 0.5 and zero slope at the transition.

From [Experiment 09](../09_taper_peak_threshold/README.md), the peak
moves inside the beam for $r<0.5$. Substituting its location
$x/L=(1-2r)/(1-r)$ into the bending stress equation gives
$g=1/[4r(1-r)]$ below 0.5 and $g=1$ otherwise. This checks the FEM labels.
C knows the threshold but only approximates the interior branch.
The same interior equation applies throughout the extrapolation test.

## Method

Train on 20 equally spaced ratios from 0.25 to 1 and 28 lengths from
0.30 to 0.69 m (560 beams). Validate one quarter of the way into each
gap at eight other lengths (152 beams). Test at 0.35, 0.45, 0.55 and
0.65 m using the same four lengths for each ratio.

- Interpolation uses 19 gap midpoints plus 0.49, 0.50 and 0.51 (88 beams).
- Extrapolation uses eight ratios from 0.15 to 0.2375 in steps of 0.0125
  (32 beams). This additional test addresses the prediction about unseen
  ranges. Both tests hold length within the training range.

Use the largest stress magnitude at 1,025 evenly spaced positions on
128 cubic Hermite elements. At 0.69 m across all ratios, doubling from
64 to 128 elements with eight sampling intervals per element reduced the
maximum relative error against theory from 1.54e-5 to 3.83e-6. Both
calculations assume linear elastic Euler–Bernoulli bending.

Both networks use three 32-unit ReLU layers, training-only standardization,
AdamW, learning rate 0.001, batch size 128 and final weights at 200 epochs.
Compute MAE in physical units per run, then average seeds 0, 1 and 2.
B sees only 20 distinct training inputs because length has been removed.

## Peak stress MAE (MPa)

| Test group | Beams | A · Direct | B · Scaled | C · Piecewise |
| --- | ---: | ---: | ---: | ---: |
| All interpolation | 88 | 0.006877 | **0.001623** | 0.008581 |
| Within range, interior peak | 28 | 0.008714 | **0.003851** | 0.026950 |
| Exactly 0.5 | 4 | 0.004342 | 0.001618 | **9.26e-8** |
| Above 0.5 | 56 | 0.006140 | 0.000509 | **8.78e-6** |
| Extrapolation | 32 | **0.270708** | 0.646191 | 0.775886 |

**Interpolation ranked B → A → C.** Scaling cut mean network MAE by
76%. For a given taper, doubling length doubles peak stress. B gets this
relationship exactly by multiplying by clamp stress. A has to learn it
from examples. This is consistent with my prediction that A has more to
learn.

C gets the clamp branch right by construction. Its tiny errors there
reflect the difference between the exact clamp stress and the sampled
FEM maximum. Below 0.5, one fitted coefficient has to describe the
entire curve. For example, matching theory exactly would require
$w=\ln(g)/[\ln(0.5/r)]^2$, which is about 0.74 at $r=0.349$ and 0.46 at
$r=0.15$. A single value cannot match both. In range, C's 28 interior
cases alone contribute $28/88\times 0.02695=0.008575$ MPa to overall
MAE, already higher than A's 0.006877 MPa. The ranking depends on how
often each regime is sampled.

**Extrapolation ranked A → B → C.** Every direct network run beat every
scaled run. Between $r=0.2375$ and $0.15$, the exact peak-to-clamp
ratio grows from 1.38 to 1.96. Averaging over lengths and seeds, A goes
from 1.38 to 1.79, B from 1.36 to 1.57 and C from 1.42 to 2.48.
Both networks underestimate the growth. C overshoots and ranks last as
expected. A and B switch places relative to my prediction.

The known length law leaves B free to learn many taper curves that agree
on the 20 training ratios and diverge below 0.25. A tracked the increase
more closely on this grid. Three seeds and a single training range cannot
establish why its fitted curve extended better or whether the advantage
persists for other splits.

## Where do the models overpredict or underpredict?

![Signed peak stress errors for interpolation and extrapolation](../../figures/31_taper_stress/peak_stress_errors.png)

Each panel shows predicted minus FEM peak stress averaged over the four
test lengths at each taper ratio. Network markers and bars show the mean
and one sample standard deviation across three seeds. The three panels
use different vertical scales, with the lower-right panel zooming in on
the transition around $r=0.5$.

The dashed vertical line marks the transition at $r=0.5$. At
$r\approx0.349$, C underpredicts by 0.060 MPa. At $r=0.15$, C overpredicts
by 1.95 MPa while A and B underpredict by 0.69 and 1.47 MPa on average.
Opposite errors can cancel in the figure. The MAE table above takes
absolute values before averaging, so it measures accuracy regardless
of direction.

## Reproduce

From the repository root with the solver and learning dependencies installed:

```sh
python -m experiments.31_taper_stress.experiment
```
