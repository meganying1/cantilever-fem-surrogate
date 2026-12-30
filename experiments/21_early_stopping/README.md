# How much patience does early stopping need?

[Experiment 20](../20_load_network/README.md) showed the three-layer shared
network fitting the training beams more closely while validation loss began
to rise. How much training could we skip while keeping a good checkpoint?

## Prediction

I expect longer patience to use at least as many epochs and maintain or
lower the best validation MSE. I don't expect it to reliably improve
physical MAE or reduce variation across seeds. A lower squared error can
come from correcting a few large misses, and extra epochs may help some
initializations more than others.

## Method

Use the same 1,000 uniform rectangular cantilevers as Experiment 20 (sampling
seed 0, split seed 42). Each design has a downward tip force and a full-span
uniform load with the same total force. Train on 700 paired designs, validate
on 200 and reserve 100 for testing. The analytical Euler–Bernoulli labels
assume slender beams with small deflections and linear elasticity. The two
targets are downward tip deflection and peak bending stress magnitude at
the clamp.

Train one shared network per PyTorch seed (0–9). Use length, inertia,
extreme fiber distance, total force, Young's modulus and the binary load
indicator. Standardize inputs and targets using the 1,400 training rows.
Use three 32-unit ReLU hidden layers, linear outputs, shuffled batches of
32, AdamW with learning rate 0.001 and weight decay 0.01, and 200 epochs.

Select weights by the lowest validation MSE across both standardized
targets and both loads. At each new minimum, record the physical MAEs by
load. Replay each loss history with the same EarlyStopping class used by
training. Patience changes when training ends, so the five settings share
the same trajectory up to their respective stopping points. With
`min_delta=0`, ties count toward patience and the first minimum wins.

The full run uses `patience=200`. Epoch 1 establishes a minimum, leaving
at most 199 consecutive misses. This guarantees 200 epochs while keeping
the best weights. The default `patience=None` would return epoch 200's
weights instead.

## Reproduce

With the [learning dependencies](../../README.md#setup), run from the
project root. The results below used PyTorch 2.5.1 on CPU.

```sh
python -m beam_design.dataset --loads
python -m experiments.21_early_stopping.experiment
```

The experiment fits ten models, prints 50 comparisons and summary
statistics, and generates the three figures below.

## Why can early stopping miss a better checkpoint?

![Seed 0 validation loss and running minimum around the stopping decision](../../figures/21_early_stopping/patience_example.png)

For seed 0, the blue curve shows validation MSE for epochs 30–100. The orange steps
track the lowest loss observed since epoch 1. With patience 10 the model
keeps epoch 45 (0.344965) and stops at the dashed line at epoch 55.
Training continues in the shaded region. The record first improves at epoch 63 and reaches
the full-run minimum at epoch 85 (0.339090). The orange dots mark the two
selected checkpoints. A temporary gap between improvements explains the
early stop. The loss history alone cannot identify a local minimum in
the training objective.

## Training cost and checkpoint selection

![Mean excess validation MSE falls as the network trains longer](../../figures/21_early_stopping/training_cost.png)

Each point averages ten seeds. Moving right costs more epochs. The dashed
line marks zero excess MSE, where the selected checkpoint matches the best
loss seen in 200 epochs. The orange point is the full run.

“1/10 missed” means that for one of the ten seeds, training stopped before
reaching the lowest validation MSE observed in that seed’s 200-epoch run.

| Patience | Mean stop | Mean selected | Epochs saved | Best MSE | Excess MSE | Seeds missing full minimum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 34.8 | 29.8 | 82.60% | 0.369359 | 0.046889 | 10/10 |
| 10 | 68.5 | 58.5 | 65.75% | 0.340354 | 0.017884 | 10/10 |
| 20 | 114.5 | 94.5 | 42.75% | 0.325167 | 0.002697 | 5/10 |
| 30 | 141.9 | 111.9 | 29.05% | 0.323006 | 0.000536 | 1/10 |
| Full run | 200.0 | 118.3 | 0% | 0.322470 | 0 | 0/10 |

Epoch savings are 100 × (200 − stopping epoch) / 200. Each epoch costs
44 optimizer updates. These are estimated savings if early stopping were
enabled during training. Replay itself runs all 200 epochs for each seed.
Excess MSE is the selected MSE minus that seed's full-run minimum, averaged
before rounding. Longer patience can only extend the observed history or
leave it unchanged, so the best MSE cannot increase.

**Patience 20 offers a useful tradeoff here.** It saves 85.5 epochs on
average with a mean MSE 0.84% above the full-run mean. Moving to 30 costs
another 27.4 epochs and recovers the full-run minimum for four more seeds.

## Physical accuracy and seed variation

![Mean change in deflection and stress MAE versus the full run with one standard deviation across seeds](../../figures/21_early_stopping/validation_mae.png)

For each seed, subtract the MAE at the best checkpoint in 200 epochs
from the early-stopping MAE. Blue dots show the mean of these paired
differences across 10 seeds. Bars span one sample standard deviation
above and below the mean. Positive values indicate larger errors with
early stopping. Negative values indicate smaller errors. Patience 20
selects the full-run checkpoint for five seeds and patience 30 for nine.

The table reports absolute MAE as mean ± one sample standard deviation
across seeds. Compare settings within a load because uniform loading
produces smaller responses on the same beam.

| Patience | Tip deflection (mm) | Tip stress (MPa) | Uniform deflection (mm) | Uniform stress (MPa) |
| --- | ---: | ---: | ---: | ---: |
| 5 | 2.678 ± 0.111 | 11.070 ± 0.399 | 1.155 ± 0.106 | 5.849 ± 0.214 |
| 10 | 2.532 ± 0.136 | 10.582 ± 0.265 | 1.089 ± 0.080 | 5.579 ± 0.207 |
| 20 | 2.391 ± 0.122 | 10.382 ± 0.245 | 1.022 ± 0.075 | 5.493 ± 0.186 |
| 30 | 2.388 ± 0.113 | 10.381 ± 0.301 | 1.033 ± 0.075 | 5.458 ± 0.233 |
| Full run | 2.395 ± 0.115 | 10.374 ± 0.291 | 1.034 ± 0.075 | 5.456 ± 0.232 |

All four mean MAEs fell from patience 5 to 20. After that, the metrics
diverged. For seed 1, increasing patience from 20 to 30 reduced standardized
MSE from 0.3275 to 0.3223 while tip stress MAE rose from 10.557 to
10.765 MPa. A checkpoint selected by combined squared error need not
minimize a particular target's absolute error.

Variation also changed unevenly. Uniform stress MAE's standard deviation
fell from 0.214 MPa at patience 5 to 0.186 at 20, then rose to 0.233 at
30. This supports my prediction that longer patience would not reliably
make performance more consistent.

The same validation beams determine checkpoint selection and reported
accuracy. The seed spread captures training randomness on this split.
An independent evaluation would be needed to establish test performance.
