# Does learning two load types hurt accuracy at fixed network depth?

## Prediction

I expect a network trained on both load types to have higher validation
error than a separate network for each load type at the same depth.
The same layers now have to learn two response patterns.

## Comparison

Use [Experiment 19](../19_load_regression/README.md)'s rectangular beams.
Each design appears twice, once with a tip force $F$ and once with a uniform
load of intensity $F/L$ over the whole span. The section, material and total
force stay fixed within each pair. The analytical targets are downward tip
deflection and peak bending stress magnitude at the clamp.

Sample 1,000 beams with seed 0 and split by design with seed 42. Train on
700 designs and evaluate on 200 unseen designs under each load. Reserve the
100 test designs. Both load types are present during shared training.

- **Separate networks** each see one load type and five inputs, $L,I,c,F,E$.
  At prediction time the known load type selects the network.
- **Shared network** sees all 1,400 training rows and adds `is_distributed`
  as a sixth input. Standardizing the balanced indicator maps tip loads to
  −1 and uniform loads to +1. This adds 32 weights relative to one separate
  network. Deploying two separate networks requires two sets of weights.

Repeat [Experiment 17](../17_network_depth/README.md)'s comparison at one
through four hidden layers, each with 32 ReLU units and a linear output layer.
Use training statistics for each fit, standardized MSE, shuffled batches of
32 and AdamW with learning rate 0.001 and weight decay 0.01.

| Training for one network | Rows per epoch | Epochs | Optimizer updates |
| --- | ---: | ---: | ---: |
| Separate, per load | 700 | 200 | 4,400 |
| Shared, equal updates | 1,400 | 100 | 4,400 |
| Shared, equal epochs | 1,400 | 200 | 8,800 |

The primary comparison matches updates per network. Each load then gets half
as many passes in the shared network. The second comparison matches passes
per load and uses as many total updates as both separate networks together.

Each depth and seed uses three networks. The two separate networks train
for 200 epochs each. The shared network trains once for 200 epochs.
At the end of epoch 100, the callback computes validation predictions and
records MAE for each load. Training continues with the same weights and
optimizer, then the experiment scores the final model at epoch 200.
The script checks that the halfway point matches one separate network's
update count before training.

Compute validation MAE in physical units for each load and target, then
average over PyTorch seeds 0 through 9. The initial three runs showed
some large differences between seeds, so I expanded the comparison to ten.
Compare within each load because the uniform responses are smaller.
A positive difference (shared MAE minus separate MAE) supports the prediction.
Identical seed numbers do not guarantee identical initializations across
input sizes. All runs use the same train and validation split, so the spread
across seeds describes training variability on these particular designs.

## Reproduce

From the project root with the [learning dependencies](../../README.md#setup),
run the following commands. The reported run used PyTorch 2.5.1 on CPU.

```sh
python -m beam_design.dataset --loads
python -m experiments.20_load_network.experiment
```

The script prints per-run errors, means, mean paired differences and the number
of seeds for which sharing increased MAE. It also regenerates both figures below.

## Validation results

Each cell shows **deflection MAE in mm / peak stress MAE in MPa**.
The tip-only means over seeds 0–2 reproduce Experiment 17 to the precision
reported there. The table below uses all ten seeds.

| Hidden layers | Load | Separate | Shared, equal updates | Shared, equal epochs |
| ---: | --- | ---: | ---: | ---: |
| 1 | Tip | 3.191 / 12.675 | 3.317 / 12.758 | 3.052 / 11.959 |
| 1 | Uniform | 1.197 / 6.337 | 1.513 / 6.831 | 1.404 / 6.327 |
| 2 | Tip | 2.630 / 10.857 | 2.711 / 10.868 | 2.557 / 10.408 |
| 2 | Uniform | 0.986 / 5.429 | 1.144 / 5.679 | 1.109 / 5.608 |
| 3 | Tip | 2.670 / 10.722 | 2.410 / 10.490 | 2.469 / 10.341 |
| 3 | Uniform | 1.001 / 5.361 | 1.042 / 5.499 | 1.089 / 5.428 |
| 4 | Tip | 2.722 / 10.711 | 2.717 / 10.678 | 2.639 / 10.592 |
| 4 | Uniform | 1.021 / 5.355 | 1.123 / 5.481 | 1.089 / 5.457 |

### Did sharing hurt accuracy?

![Shared minus separate validation MAE by depth and load type](../../figures/20_load_network/sharing_effect.png)

For each seed, subtract the separate network’s MAE from the shared network’s
MAE at the same depth and load. Each dot shows the mean of those ten
differences. A dot above the dashed line means sharing increased average
error. A dot below it means sharing improved accuracy.

The bars extend one sample standard deviation above and below each mean.
They show how much the effect varied across seeds. They are not confidence
intervals for the mean.

**Equal updates (blue).** The results partly support my prediction.
Sharing increased 12 of 16 mean errors across depth, load and target.
All eight uniform-load means increased. For example, at one layer the
uniform stress MAE rose by 0.493 MPa, with higher error in all ten seeds.
For tip loads, both means increased at one and two layers and decreased at
three and four. At three layers, tip deflection MAE fell from 2.670 to
2.410 mm, a change of −0.260 mm. Nine of ten seeds improved.

**Equal epochs (orange).** Sharing increased 7 of 16 means, all under
uniform loading. Both tip-load means improved at every depth. The only
uniform-load improvement was a 0.010 MPa drop in one-layer stress MAE.
Giving the shared network more updates did not consistently close the
uniform-load gap.

**Seed variation matters.** At two layers and equal updates, mean tip
stress MAE rose by 0.011 MPa even though only three seeds got worse.
At four layers, tip deflection changed by just −0.005 mm on average,
with five seeds on either side of zero.

To check how much a single run influenced the result, I left out each
seed in turn and averaged the other nine paired differences. With equal
updates, all eight uniform-load means stayed positive in every check.
For tip deflection, the three-layer improvement also persisted (−0.294 to
−0.232 mm). At four layers the range crossed zero (−0.104 to +0.094 mm),
so the apparent improvement depended on which seeds were included.
These ranges describe sensitivity to training randomness on one fixed
validation set.

### Does the three-layer network show signs of overfitting?

At three layers, mean deflection MAE rose for both loads from epoch 100
to 200. I chose this depth after seeing the results to investigate whether
the shared network continued to improve on the training beams.

![Training and validation loss by load for the three-layer shared network](../../figures/20_load_network/learning_curves.png)

The blue and orange curves show mean training and validation loss across
ten seeds. At each epoch's end, evaluate both splits with the same fixed
weights. For each target, divide the prediction error by its standard
deviation across all 1,400 shared training rows, then square it. Average
over the two targets and the beams within each load and split. The panels
use different vertical ranges to make the smaller uniform-load changes
visible. Both use the same training statistics.

The dashed line marks 4,400 updates. Dots mark the two comparison epochs.

| Load | Training MSE, 100 → 200 | Validation MSE, 100 → 200 | Seeds with higher validation MSE |
| --- | ---: | ---: | ---: |
| Tip | 0.3440 → 0.2636 | 0.5538 → 0.5827 | 8/10 |
| Uniform | 0.0697 → 0.0570 | 0.1193 → 0.1276 | 9/10 |

Training loss kept falling while validation loss flattened and then rose
slightly for both loads. The same pattern holds when comparing averages
over epochs 81–100 and 181–200. This is consistent with mild overfitting
on both loads. The curves do not establish that one load gained at the
other's expense. They combine both targets, so they cannot explain every
change in physical MAE. For example, tip stress MAE improved from 10.490
to 10.341 MPa even as combined tip validation MSE rose.

### Why can the two loads behave differently?

For the same total force, uniform loading multiplies tip-load deflection by
3/8 and stress by 1/2. Standardizing each load separately cancels these
positive factors because the mean and standard deviation scale together.
With the same seeds and beam order, the two separate networks therefore
learn nearly identical standardized targets. Their physical MAEs scale
by the same factors.

The shared network uses one mean and standard deviation per target across
both loads. For example, the same fractional stress error on a given beam
produces twice the absolute error under tip loading and contributes four
times as much squared error after shared scaling. This may help explain
the uneven tradeoff. The comparison cannot isolate scaling, capacity or
optimization as the cause.

These results describe two known load patterns on new beams. They do
not test an unseen load distribution.
