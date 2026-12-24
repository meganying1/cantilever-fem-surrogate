# Can a small neural network learn the beam response?

How accurately does one hidden layer predict tip deflection and peak bending
stress within the training region and when only length exceeds its range?

## Prediction

I expect the neural network to extrapolate less accurately than log-linear
regression. I expect it to trail log-linear regression even within the training
range, partly because I'm starting with a small network.

## Method

Repeat Experiment 13 on uniform rectangular cantilevers with a transverse tip
load. The five inputs are length, second moment of area, extreme fiber distance,
force magnitude and Young's modulus. Both outputs are positive magnitudes.
The analytical Euler–Bernoulli labels assume slender beams, small deflections
and linear elasticity. Peak bending stress occurs at the clamp.

Use the same 700 training and 200 validation rows (sampling seed 0, split seed
42). Leave the 100 test rows untouched. Fit raw and log-linear least squares
and a 5 → 32 → 2 network with ReLU on the hidden layer and linear outputs.
Standardize the network inputs and targets using training statistics alone.
Train for 200 epochs with shuffled batches of 32, AdamW (learning rate 0.001,
weight decay 0.01) and mean squared error (MSE). Use the final epoch for each
PyTorch seed (0, 1, 2). Average the three MAEs after restoring physical units.

The full validation split provides a direct comparison with Experiment 13.
For a controlled length comparison, start with validation rows inside the
five-dimensional training convex hull in **both** raw and log coordinates.
Set length to 1.25 m, beyond the 1 m sampling limit, and recompute both
labels. Keep both members of a pair only if the longer beam still satisfies
δ/L ≤ 0.1. Increasing length preserves L/h ≥ 10. This leaves 84 pairs.

Run from the repository root with the data, solver and learning dependencies.
The recorded run used CPU PyTorch 2.5.0.

```sh
python -m beam_design.dataset
python -m experiments.16_small_neural_network.experiment
```

## Results

| Evaluation rows | Model | Deflection MAE (mm) | Peak stress MAE (MPa) |
| --- | --- | ---: | ---: |
| All validation (200) | Raw linear | 4.882 | 16.58 |
| | Log-linear | 6.837e-13 | 5.729e-13 |
| | Neural network | 3.290 | 12.67 |
| Interpolation (84) | Raw linear | 3.866 | 11.66 |
| | Log-linear | 2.613e-13 | 2.314e-13 |
| | Neural network | 2.291 | 6.053 |
| Extrapolation at 1.25 m (84) | Raw linear | 21.68 | 21.48 |
| | Log-linear | 3.331e-12 | 6.573e-13 |
| | Neural network | 16.66 | 15.91 |

**Both comparisons use validation data.** Interpolation uses 84 of the 200
validation beams that fall inside the training convex hulls in both raw and
log feature space and still satisfy the small-deflection limit when lengthened.
For extrapolation, we lengthened those same 84 designs to 1.25 m and
recalculated the analytical tip deflection and peak stress. The 100 test
beams remained untouched.

![Training and validation MSE decline over 200 epochs](../../figures/16_small_neural_network/learning_curves.png)

Lines show the mean across seeds and shading spans the minimum to maximum.
Training loss averages batches during updates. Validation loss uses the
weights at the end of each epoch. Both curves still decline slowly at epoch 200.

### Varying length for one beam

![Predicted and analytical tip deflection and peak stress versus length](../../figures/16_small_neural_network/length_extrapolation.png)

Of the 84 matched designs, choose the one closest to the median analytical
deflection at 1.25 m, independently of prediction errors. Hold width (34.05 mm),
height (10.47 mm), force (2.633 N) and modulus (54.09 GPa) fixed. Sweep 301
lengths from the slenderness limit (about 0.105 m) to 1.25 m. The dashed
line marks the longest training beam (0.999 m). Points to its left can still
fall outside the joint training hulls. Thin green lines show individual neural
network runs. The thick green line shows their mean prediction at each
length. Blue circles sample the log-linear predictions. The shaded region
below zero marks physically invalid predictions for both magnitudes.

The blue circles follow the analytical curves throughout. At 1.25 m the
network predicts 36.98 mm of deflection, compared with 28.45 mm from raw
regression and 9.73 mm analytically. Here raw regression is closer despite
its higher MAE across all 84 longer beams. For stress the network is closer
(16.82 MPa versus 34.12 MPa), though both exceed the analytical 5.29 MPa.

Both responses should increase with length. Across the 300 intervals between
adjacent samples, predicted deflection decreased in 23, 23 and 10 intervals
for seeds 0, 1 and 2, respectively. The mean deflection never decreased.
Stress decreased in 50, 76 and 49 intervals, and the mean still decreased
in 26. Averaging hides some of the local errors visible in individual runs.
These counts depend on the spacing of the sampled lengths.

## Interpretation

Every seed beat raw linear regression and trailed log-linear regression on
both targets in all three comparisons. The ranking supports the prediction.
One architecture cannot establish whether its size caused the gap.

For fixed F, E, I and c, deflection δ = FL³/(3EI) grows cubically with length,
while peak stress σ = FLc/I grows linearly. Taking logs makes both equations
affine in the log inputs, so log-linear regression recovers the analytical
responses to numerical precision. A ReLU network uses straight segments along
the length axis. It can change slopes between segments, but extending the
last segment cannot reproduce cubic growth. Even for stress it must learn
how the slope Fc/I varies across beams.

The matched comparison holds the other inputs fixed. Larger responses can
also increase absolute errors, so the jump in MAE alone does not establish
a corresponding increase in relative error. The paired MAEs cover one longer
length and exclude beams that would deflect too far at that length.
