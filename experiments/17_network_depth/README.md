# Does a deeper network predict beam response more accurately?

## Prediction

I expect validation error to decrease as I add hidden layers. I don't expect
the same improvement to necessarily carry over to longer beams because added
depth may not help outside the training range.

After seeing mixed results for three layers, I expect diminishing returns
from a fourth layer and different outcomes for deflection and stress.

## Design

Change the number of ReLU hidden layers while keeping 32 neurons per layer.
Each model takes L, I, c, F and E and returns two magnitudes, downward tip
deflection and peak bending stress at the clamp. The output layer is linear.

| Hidden layers | Architecture | Trainable parameters |
| ---: | --- | ---: |
| 2 | 5 → 32 → 32 → 2 | 1,314 |
| 3 | 5 → 32 → 32 → 32 → 2 | 2,370 |
| 4 | 5 → 32 → 32 → 32 → 32 → 2 | 3,426 |

Each additional layer adds 32 × 32 weights and 32 biases. This measures the
effect of adding layers at fixed width and training budget. It cannot isolate
depth from parameter count, and equal epochs do not imply equal compute.

Reuse [Experiment 16](../16_small_neural_network/README.md)'s uniform
rectangular cantilevers with a downward tip load and analytical Euler–Bernoulli
labels. Use the same data seed (0), split seed (42), 700 training rows and
200 validation rows. Leave all 100 test rows untouched.

Use the one-layer result from Experiment 16 as a reference without refitting it.
Train each new architecture with PyTorch seeds 0, 1 and 2. Use training statistics
to standardize inputs and targets, shuffled batches of 32, AdamW with learning
rate 0.001 and weight decay 0.01, and MSE across both standardized targets.
Compare the final epoch (200) for every run. Reusing seed numbers does not
guarantee identical initial weights or batch order across architectures.

## How to judge the prediction

1. **Validation** — Check whether mean absolute error (MAE) falls at both
   steps, from two to three layers and from three to four. Judge deflection and
   stress separately. Check individual seeds for reversals.
2. **Matched originals** — Repeat on the 84 validation designs inside both
   raw and log training hulls that still satisfy the small-deflection limit
   when lengthened. This subset overlaps the full validation set.
3. **Extrapolation** — Compare depths on those same 84 designs at 1.25 m,
   beyond the 1 m sampling limit. Keep F, E, I and c fixed. Recompute
   δ = FL³/(3EI) and σ = FLc/I. Check whether the depth ranking persists.
   Larger absolute errors on longer beams alone cannot establish worse
   generalization because response magnitudes also grow.

Compute the mean of absolute prediction errors in physical units within each
run, then average those MAEs across the three seeds. A reversal between depths
or targets warrants reporting the tradeoff instead of picking a single winner.

## Run

From the repository root with the same dependencies as Experiment 16, generate
the splits if needed and run the nine fits.

```sh
python -m beam_design.dataset
python -m experiments.17_network_depth.experiment
```

## Results

Mean MAE across three CPU runs per depth using PyTorch 2.5.0. The reference
column uses the previously verified one-layer run from Experiment 16. Bold
marks the lowest mean for each target and group.

| Evaluation group | Target | 1 layer (reference) | 2 layers | 3 layers | 4 layers |
| --- | --- | ---: | ---: | ---: | ---: |
| Validation (200) | Deflection (mm) | 3.290 | **2.664** | 2.768 | 2.698 |
| Validation (200) | Peak stress (MPa) | 12.671 | 11.039 | 10.790 | **10.458** |
| Matched originals (84) | Deflection (mm) | 2.291 | 1.448 | 1.400 | **1.297** |
| Matched originals (84) | Peak stress (MPa) | 6.053 | 4.470 | 4.274 | **4.075** |
| Same designs at 1.25 m (84) | Deflection (mm) | 16.664 | 13.997 | **13.018** | 13.323 |
| Same designs at 1.25 m (84) | Peak stress (MPa) | 15.906 | 12.476 | 12.788 | **12.081** |

## Interpretation

The fourth layer improved both validation targets relative to three layers.
Two layers still gave the lowest full-validation deflection MAE, beating four
by just 0.034 mm. Validation stress improved at every step. The fourth layer
reduced stress MAE by 0.332 MPa, slightly more than the third layer's
0.249 MPa improvement. The gains were smaller than the initial jump from
one to two layers, but did not shrink consistently with depth.

For the matched originals, four layers gave the lowest mean error on both
targets. After lengthening these same beams, adding a fourth layer raised
deflection MAE by 0.305 mm and lowered stress MAE by 0.707 MPa. This split
supports the prediction of mixed results. The four-layer stress MAEs at
1.25 m ranged from 9.978 to 16.234 MPa across seeds. With only three seeds
and one extrapolation length, the small differences in means may be sensitive
to which runs are included.

More ReLU layers allow additional changes of slope along the length axis.
That flexibility can help approximate cubic deflection within the data, but
the network has no constraint enforcing cubic growth beyond it.
