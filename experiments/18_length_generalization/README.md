# How does network accuracy change as new beams get longer?

## Prediction

I expect broadly similar results to the earlier experiments. I'm less sure
how the depths will compare as the beams get longer.

## Method

Retain the uniform rectangular cantilevers, transverse tip load, and training
protocol from Experiments 16 and 17. Use analytical Euler–Bernoulli magnitudes
for tip deflection $FL^3/(3EI)$ and peak bending stress $FLc/I$ at the clamp.
Fit raw and log-linear least squares and ReLU networks with one to four
32-unit hidden layers to the same 700 training beams (sampling seed 0, split
seed 42). Standardize networks using training statistics. Monitor the same
200 validation beams, leave the 100 test beams untouched, and use epoch 200
with AdamW, learning rate 0.001, weight decay 0.01 and shuffled batches of 32.

Draw 500 fresh valid beams per interval using five independent NumPy streams
spawned from seed 18. Sample length log-uniformly within each interval.
Independently resample width (5–50 mm), height (5–100 mm), force (1–100 N)
and Young's modulus (10–200 GPa) log-uniformly. Keep $L/h ≥ 10$ and
$δ/L ≤ 0.1$. All models see the same evaluation rows, with no training on
these rows. These comparisons measure performance on each population.
Experiment 16's paired comparison isolates length for a fixed design.

Run from the repository root with the data, solver and learning dependencies.
The recorded run used CPU PyTorch 2.5.0. A repeat with CPU PyTorch 2.5.1 reproduced the reported means.

```sh
python -m beam_design.dataset
python -m experiments.18_length_generalization.experiment
```

## Sampling and coverage

Each row summarizes 500 retained beams. Height compares all candidates with
those retained. Response means use retained beams only.

| Length (m) | Drawn | Inside both hulls | Median height before → after (mm) | Mean deflection (mm) | Mean stress (MPa) |
|---|---:|---:|---:|---:|---:|
| 0.75–1.00 | 638 | 192 | 23.18 → 28.13 | 10.57 | 14.29 |
| 1.00–1.25 | 610 | 0 | 23.12 → 28.43 | 15.86 | 14.91 |
| 1.25–1.50 | 668 | 0 | 22.73 → 33.63 | 19.45 | 13.99 |
| 1.50–1.75 | 671 | 0 | 24.57 → 36.66 | 23.26 | 12.45 |
| 1.75–2.00 | 702 | 0 | 21.37 → 35.10 | 32.57 | 15.21 |

The shortest interval is within the original length sampling range, but only
192 beams lie inside the five-input training convex hull in both raw and log
coordinates. It is a mixed baseline. Longer beams must satisfy a more
restrictive small-deflection condition because $δ/L = FL^2/(3EI)$.
The filters shift the mix toward taller sections, which can lower stress.

## Results

![Mean network errors by length interval and depth](../../figures/18_length_generalization/length_errors.png)

Each marker averages the metric over three separate fits (seeds 0, 1, 2).
The dashed line marks the 1 m training sampling limit. MAE gives physical
error. Weighted absolute percentage error (WAPE) is 100 times the sum of
absolute errors divided by the sum of absolute analytical responses in the
interval. Large responses carry more weight. Values can exceed 100%.

Each cell below gives **deflection MAE (mm) / stress MAE (MPa)**.

| Length (m) | Raw linear | 1 layer | 2 layers | 3 layers | 4 layers |
|---|---:|---:|---:|---:|---:|
| 0.75–1.00 | 10.46 / 17.55 | 6.40 / 9.60 | 5.13 / 8.25 | 5.02 / 8.06 | 4.73 / 6.91 |
| 1.00–1.25 | 15.12 / 19.00 | 10.10 / 14.01 | 8.47 / 10.11 | 8.51 / 9.47 | 7.99 / 8.74 |
| 1.25–1.50 | 20.76 / 21.59 | 12.43 / 18.54 | 11.51 / 11.95 | 11.20 / 10.89 | 11.60 / 11.41 |
| 1.50–1.75 | 24.79 / 22.99 | 15.20 / 24.55 | 14.73 / 13.86 | 13.89 / 13.02 | 16.43 / 14.78 |
| 1.75–2.00 | 32.21 / 27.85 | 20.49 / 31.20 | 21.04 / 17.96 | 19.53 / 17.51 | 24.33 / 20.91 |

Log-linear MAE stayed below 5 × 10⁻¹² mm and 6 × 10⁻¹³ MPa throughout.
Both target equations are affine in log coordinates. This result depends
on the analytical labels and the choice of physical features.

## Interpretation

The expectation of similar behavior held broadly. Every network's MAE grew
with length for both targets, and adding layers helped unevenly. Four layers
gave the lowest network MAEs in the first two intervals. Three layers gave
the lowest in the last three. In the longest interval, even one layer beat
four for deflection (20.49 versus 24.33 mm).

Response scale explains part of the increase. For three layers, deflection
MAE rose from 5.02 to 19.53 mm while WAPE rose from 47.5% to 60.0%.
Mean stress changed little between those intervals, yet stress WAPE rose
from 56.4% to 115.1%. A linear dependence on length for fixed geometry
does not guarantee accurate stress predictions across designs because
the slope varies with force and section properties.

The ranking is sensitive to initialization and batch order. Four-layer
stress MAEs in the longest interval were 38.43, 11.56 and 12.73 MPa.
Only three training runs and one sampled population per interval were
evaluated. These means give limited evidence for choosing a depth.
