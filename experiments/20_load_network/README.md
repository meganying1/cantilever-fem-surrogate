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

Use the final epoch for each fit. Compute validation MAE in physical units
for each load and target, then average over PyTorch seeds 0, 1 and 2.
Compare within each load because the uniform responses are smaller.
A positive difference (shared MAE minus separate MAE) supports the prediction.
Identical seed numbers do not guarantee identical initializations across
input sizes. The two shared fits start from the same seed at each depth.

## Reproduce

From the project root with the [learning dependencies](../../README.md#setup),
run the following commands. The reported run used PyTorch 2.5.1 on CPU.

```sh
python -m beam_design.dataset --loads
python -m experiments.20_load_network.experiment
```

The script prints per-run errors, means, paired differences and the number
of seeds for which sharing increased MAE.

## Validation results

Each cell shows **deflection MAE in mm / peak stress MAE in MPa**.
The tip-only results reproduce Experiment 17 to the precision shown.

| Hidden layers | Load | Separate | Shared, equal updates | Shared, equal epochs |
| ---: | --- | ---: | ---: | ---: |
| 1 | Tip | 3.290 / 12.671 | 3.278 / 12.493 | 3.007 / 11.831 |
| 1 | Uniform | 1.234 / 6.336 | 1.515 / 6.638 | 1.379 / 6.131 |
| 2 | Tip | 2.664 / 11.039 | 2.834 / 11.228 | 2.611 / 10.234 |
| 2 | Uniform | 0.999 / 5.519 | 1.206 / 5.844 | 1.143 / 5.430 |
| 3 | Tip | 2.768 / 10.790 | 2.430 / 10.808 | 2.397 / 10.721 |
| 3 | Uniform | 1.038 / 5.395 | 1.061 / 5.594 | 1.059 / 5.582 |
| 4 | Tip | 2.698 / 10.458 | 2.578 / 10.853 | 2.470 / 10.821 |
| 4 | Uniform | 1.012 / 5.229 | 1.100 / 5.723 | 1.057 / 5.570 |

### Did sharing hurt accuracy?

**Partly.** With 4,400 updates per network, sharing increased mean MAE in
12 of 16 depth, load and target comparisons. All eight uniform-load means
increased. For tip loading, only the two-layer network got worse on both
targets. At three layers, tip deflection MAE fell by 0.338 mm across the
seed average and improved in all three runs.

**Training budget changed the answer.** At 200 epochs, only 7 of 16 means
increased. Tip deflection improved for all 12 depth and seed combinations,
while mean uniform deflection error remained higher at every depth. At two
layers, tip stress MAE went from 11.039 MPa with a separate network to
11.228 MPa with equal updates and 10.234 MPa with equal epochs.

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

The table averages only three seeds. For example, at three layers and
equal updates, uniform deflection MAE increased by 0.023 mm on average
but increased in only one run. These results describe two known load
patterns on new beams. They do not test an unseen load distribution.
