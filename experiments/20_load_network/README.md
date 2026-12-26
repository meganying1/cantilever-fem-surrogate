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
of seeds for which sharing increased MAE.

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

**Equal updates.** The results partly support my prediction.
Sharing increased 12 of 16 mean errors across depth, load and target.
All eight uniform-load means increased. For example, at one layer the
uniform stress MAE rose by 0.493 MPa, with higher error in all ten seeds.
For tip loads, both means increased at one and two layers and decreased at
three and four. At three layers, tip deflection MAE fell from 2.670 to
2.410 mm, a change of −0.260 mm. Nine of ten seeds improved.

**Equal epochs.** Sharing increased 7 of 16 means, all under
uniform loading. Both tip-load means improved at every depth. The only
uniform-load improvement was a 0.010 MPa drop in one-layer stress MAE.
Giving the shared network more updates did not consistently close the
uniform-load gap.

**Seed variation matters.** At two layers and equal updates, mean tip
stress MAE rose by 0.011 MPa even though only three seeds got worse.
At four layers, tip deflection changed by just −0.005 mm on average,
with five seeds on either side of zero. The counts summarize comparisons
on the same beams and include both outputs of each network. They are
descriptive, and small differences can change sign across runs.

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
