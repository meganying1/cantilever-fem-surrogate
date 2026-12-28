# Does logging change which section inputs work best?

All four models are neural networks. They receive length $L$, tip force $F$
and Young’s modulus $E$. Two choices vary independently across the four fits
for each seed.

- **Section inputs.** Use either the outer width, height and wall thickness
  $(b,h,t)$ or the second moment of area and extreme-fiber distance $(I,c)$.
- **Preprocessing.** Either keep all inputs and targets in physical units
  or take natural logs of all inputs and both targets before standardizing.

## Prediction

I expect **D → C → B → A** from lowest to highest validation MAE for both
deflection and stress. I expect $I$ and $c$ to work better within each pair
because the equations use those properties directly. I also expect logging
to make the relationships easier to learn, enough for logged dimensions
to beat unlogged section properties.

## What changes when we take logs?

For a uniform hollow rectangular cantilever under a downward tip load,
linear elastic Euler–Bernoulli theory gives the downward tip deflection
and the magnitude of peak bending stress at the clamp.

$$
\delta=\frac{FL^3}{3EI},\qquad |\sigma|_{\max}=\frac{FLc}{I},
\qquad I=\frac{bh^3-(b-2t)(h-2t)^3}{12},\qquad c=\frac h2.
$$

Both feature sets contain enough information to calculate the targets.
With $I$ and $c$, logging turns the two response equations into linear
relationships. With $b,h,t$, the network still has to learn how the hollow
interior affects stiffness. Taking logs cannot separate the subtraction in $I$.

## Controlled comparison

[Experiment 23](../23_wall_thickness/README.md) tested A and B as its E and F.
[Experiment 24](../24_log_transforms/README.md) tested D. C completes the
comparison. We retrain all four on the same splits.

- Dataset seed 0 generates 1,000 designs with five wall thicknesses each.
  Split seed 42 keeps each design together, assigning 700 designs to training,
  200 to validation and 100 to the unused test set.
- Each network has three 32-unit ReLU layers and two outputs. The dimensions
  network has six inputs and the section properties network has five.
  Seeds 0, 1 and 2 control initialization. Resetting the seed to the run seed
  plus 1,000 after initialization matches batch order across input sizes.
- Each fit standardizes inputs and targets using training statistics and
  minimizes standardized MSE with AdamW for 200 epochs at a learning rate
  of 0.001 and batch size 128. Logging targets changes the loss as well as
  the relationship the network learns.
- Restore physical units before scoring. For each seed, average absolute and
  squared errors separately over the same 1,000 validation rows. The table
  reports the mean of each metric across the three seeds.

## Validation results

| Model | Section inputs | Logs | Deflection MAE (mm) | Stress MAE (MPa) | Deflection MSE (mm²) | Stress MSE (MPa²) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| A | $b,h,t$ | None | 0.9433 | 3.3061 | 5.77666 | 49.6905 |
| B | $I,c$ | None | 1.8686 | 11.1491 | 18.08620 | 716.7443 |
| C | $b,h,t$ | Inputs and targets | 0.0987 | 0.4560 | 0.07497 | 1.4964 |
| D | $I,c$ | Inputs and targets | **0.0749** | **0.3104** | **0.07454** | **0.6285** |

**Logging reversed which section inputs performed best.** Mean validation
MAE ranked **D → C → A → B** for both targets. Without logs, dimensions
beat section properties in every seed, contradicting my prediction for
the raw pair. With logs, using section properties reduced mean deflection
MAE by 24% and mean stress MAE by 32% relative to dimensions.

The advantage was more consistent for stress. D had lower stress MAE in
all three seeds, but C had lower deflection MAE for seed 0 (0.0776 mm
versus 0.0963 mm). Mean deflection MSE differed by less than 1%. Three
seeds on one split give limited evidence about the size of that advantage.

Logging reduced mean MAE by at least 86% for either feature set and either
target. This supports the prediction that preprocessing matters even when
the network must learn the geometry. The comparison cannot separate the
effects of logging features and logging targets.

## Run from the repository root

```sh
python -m pip install -e ".[solver,data,experiments,learning]"
python -m experiments.25_feature_representation.experiment
```

The command generates data in memory and prints per-seed metrics and means.
The reported run used PyTorch 2.6.0 on CPU with one thread.
