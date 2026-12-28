# Do log transformations help a network learn the effect of wall thickness?

In [Experiment 23](../23_wall_thickness/README.md), Model F predicted nearly
constant deflection as the wall thickened on an example beam. This experiment
keeps the same five inputs and changes which quantities the network sees on
a logarithmic scale.

All four networks receive length $L$, second moment of area $I$,
extreme-fiber distance $c$, tip force $F$ and Young’s modulus $E$. None
receives outer width $b$, height $h$ or wall thickness $t$ directly.

## Prediction

I expect **C → D → B → A** from lowest to highest validation MAE. Logging
$I$ should make changes in small values of $I$ easier to distinguish.
Logging all inputs should further simplify the relationships. I favor C
over D because C still penalizes squared errors in physical quantities
after standardization, while D penalizes errors in log space.

| Model | Inputs logged | Targets logged |
| --- | --- | --- |
| A (Experiment 23’s F) | None | None |
| B | $I$ only | None |
| C | All five | None |
| D | All five | Tip deflection and peak stress |

## How thickness enters the model

For a uniform hollow rectangular cantilever, the section properties are

$$
I=\frac{bh^3-(b-2t)(h-2t)^3}{12},\qquad c=\frac{h}{2}.
$$

Within each design, only $t$ varies. **Only $I$ changes among the five
inputs.** A thicker wall increases $I$. Under linear elastic Euler–Bernoulli
theory, both the downward tip displacement and the magnitude of the peak
bending stress at the clamp decrease as a result.

$$
\delta=\frac{FL^3}{3EI},\qquad |\sigma|_{\max}=\frac{FLc}{I}.
$$

Logging $I$ converts every doubling into an increase of $\ln 2$, regardless
of the starting value. With both inputs and targets logged, the two
relationships become linear in the logged features.

$$
\begin{aligned}
\ln\delta &= \ln F + 3\ln L - \ln E - \ln I - \ln 3,\\
\ln |\sigma|_{\max} &= \ln F + \ln L + \ln c - \ln I.
\end{aligned}
$$

## Controlled comparison

- **Data.** Seed 0 generates 1,000 designs with five wall thicknesses each.
  Seed 42 assigns whole designs to training (700), validation (200) and test
  (100). The test set stays unused.
- **Training.** Each network has three 32-unit ReLU layers and trains for
  200 epochs with AdamW, a learning rate of 0.001 and batches of 128.
  Seeds 0, 1 and 2 give three fits per model. Each seed uses the same initial
  weights and batch order across all four transformations.
- **Training loss.** Each network minimizes MSE after standardization using
  training statistics. A, B and C standardize the physical targets. D takes
  their natural logs first, so its loss penalizes squared log ratios.

## Validation results

For each run, reverse target standardization and exponentiate D’s outputs.
Compute each prediction error in mm or MPa, then average its absolute value
(MAE) or its square (MSE) over the 1,000 validation rows. The table averages
these per-run metrics across three seeds.

| Model | Deflection MAE (mm) | Stress MAE (MPa) | Deflection MSE (mm²) | Stress MSE (MPa²) |
| --- | ---: | ---: | ---: | ---: |
| A · Raw inputs | 1.8686 | 11.1491 | 18.0862 | 716.7443 |
| B · Log inertia only | 0.6775 | 2.7370 | 2.3857 | 24.3561 |
| C · Log all inputs | 0.2575 | 1.5397 | 0.1792 | 8.6719 |
| D · Log inputs and targets | **0.0749** | **0.3104** | **0.0745** | **0.6285** |

**MAE.** Logging inertia alone reduced deflection MAE by 64% relative to A.
Contrary to my prediction, D beat C by 71% on deflection MAE and 80% on
stress MAE.

**Additional MSE check.** Does D still outperform C when large physical
errors carry more weight? D reduced deflection MSE by 58% and stress MSE by
93% relative to C. Both metrics ranked the models **D → C → B → A** for
both targets in every seed.

D’s advantage is consistent with the network learning the linear relationships
more easily. The C–D comparison also changes how the loss weights errors,
so it cannot isolate the contribution of linearity alone.

## Does the network respond to thicker walls?

![Predicted deflection and stress on one beam. Raw predictions stay nearly flat, while logging both inputs and targets brings all three runs close to the analytical curves.](../../figures/24_log_transforms/thickness_sweep.png)

The sweep uses the same validation design as Experiment 23, selected for
its mean deflection closest to the median across designs. Wall thickness
varies over 101 points from 1.49 to 3.56 mm. Dashed black curves show the
analytical responses, thin green lines show the three runs and thick green
lines show their mean in physical units.

Analytical deflection falls from 1.518 to 0.831 mm. A’s mean prediction
falls by only 0.007 mm. Its error shrinks mainly because the analytical
curve approaches a nearly constant prediction. B recovers the downward
trend, but its three predictions at the thinnest wall range from 1.067 to
2.012 mm. D’s mean falls from 1.511 to 0.838 mm, following the analytical
curve closely. This single sweep illustrates sensitivity to thickness.
It cannot establish whether thicker walls generally improve accuracy.

## Run from the repository root

```sh
python -m pip install -e ".[solver,data,experiments,learning]"
python -m experiments.24_log_transforms.experiment
```

The command generates the data in memory, prints per-seed and mean validation
MAE and MSE, and regenerates the figure. The reported run used PyTorch 2.6.0 on CPU
with one thread. Other builds may produce different results.
