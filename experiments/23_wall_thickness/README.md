# Can a network compensate for missing wall thickness?

## Prediction

I expect both models to struggle when thickness is missing because the same
inputs can produce different deflections and stresses. With thickness
included, I expect the network to beat log-linear regression because it can
learn the nonlinear interactions between width, height and thickness.
I expect the network using section properties to do even better because the
governing equations relate the outputs more directly to I and c.

## Run from the repository root

```sh
python -m pip install -e ".[solver,data,experiments,learning]"
python -m experiments.23_wall_thickness.experiment
```

The command generates the dataset in memory, prints validation metrics for
each fit and regenerates both figures. No external CSVs are needed.

## Controlled comparison

Every model receives length L, tip force F and Young’s modulus E. The table
lists the remaining inputs. The letters identify models in the results below.
The figures use the same input order, top to bottom in the error plot and
left to right in the thickness sweep.

| Section inputs | Log-linear | Neural network |
| --- | --- | --- |
| Width and height (b, h) | A | D |
| Width, height and thickness (b, h, t) | B | E |
| Section properties (second moment of area I and extreme-fiber distance c) | C | F |

For a uniform rectangular tube with a downward tip force, linear
Euler–Bernoulli theory gives the positive tip displacement and clamp stress
magnitude. All quantities use SI units internally.

$$
I=\frac{bh^3-(b-2t)(h-2t)^3}{12},\quad c=\frac h2,
\quad \delta=\frac{FL^3}{3EI},\quad |\sigma|_{max}=\frac{FLc}{I}.
$$

- **Data.** Seed 0 samples 1,000 designs. Draw L, h, F and E log-uniformly
  from 0.1–1 m, 5–100 mm, 1–100 N and 10–200 GPa. Draw b/h uniformly
  from 0.5–1.5. Each design gets one random t/min(b,h) in each of five
  equal intervals from 0.08 to 0.22. Require L/h ≥ 10 and reject the full
  design if the thinnest wall gives δ/L > 0.1. This filters out some
  flexible designs.
- **Splits.** Seed 42 assigns 700/200/100 whole designs to training,
  validation and test. Keeping all five variants together gives 3,500
  training rows and 1,000 validation rows. The 500 test rows stay unused.
- **Fitting.** Regressions minimize squared log residuals. Networks use
  three 32-unit ReLU layers, AdamW at 0.001, batch size 128 and 200 epochs
  (5,600 updates). They minimize MSE on standardized targets, using
  training statistics for inputs and targets. Each network uses the final
  weights for seeds 0, 1 and 2. Resetting the RNG to seed + 1000 after
  initialization matches batch order across representations.

## Validation results

Each entry is a single fit or the mean of three per-seed errors. Training
used PyTorch 2.6.0 on CPU with one thread. Other builds may differ.

| Model | Deflection MAE (mm) | Stress MAE (MPa) | Deflection MSE (mm²) | Stress MSE (MPa²) |
| --- | ---: | ---: | ---: | ---: |
| A | 0.7539 | 4.358 | 3.371 | 106.83 |
| B | 0.0829 | 0.487 | 0.0471 | 1.556 |
| C | 2.53e-14 | 1.96e-13 | 2.59e-27 | 1.39e-25 |
| D | 1.2921 | 6.230 | 10.171 | 215.05 |
| E | 0.9433 | 3.306 | 5.777 | 49.69 |
| F | 1.8686 | 11.149 | 18.086 | 716.74 |

![Log-linear regression has lower validation MAE than all three matched network runs for each input set and both targets.](../../figures/23_wall_thickness/validation_mae.png)

Each point summarizes errors on the same 1,000 validation rows from 200
designs. Blue rings show log-linear MAE. Green dots show the mean of three
network MAEs, with whiskers from the lowest to the highest run. For example,
E’s deflection MAE averaged 0.943 mm and ranged from 0.812 to 1.057 mm.
These ranges describe variation across seeds on a fixed split.

**Adding thickness helped both models.** A and D must predict one value per
design even though its five labels differ. Giving E the thickness reduced
mean MAE relative to D by 27% for deflection and 47% for stress.

**With thickness included, log-linear regression (B) beat the network (E).
The network using dimensions (E) also beat the network using section
properties (F).** Both results held for both targets across all three seeds and
contradicted my predictions. B can capture the power laws in load, length
and modulus and approximate the geometry over this limited range. C
reproduces the analytical equations to numerical precision. The regressions
and networks also differ in preprocessing and loss, so this comparison
cannot isolate the effect of architecture alone.

## What changes as the wall thickens?

![Deflection and stress fall as the wall thickens. Model C follows the analytical curves, while all three F runs stay nearly flat.](../../figures/23_wall_thickness/thickness_sweep.png)

Select the validation design whose mean analytical deflection is closest
to the median across designs. Vary only t across 101 points between its
thinnest and thickest sampled walls. This diagnostic sweep stays separate
from the validation metrics.

Thin green lines show individual network runs and the dark green line shows
their mean. Blue rings mark every tenth log-linear prediction, including
both endpoints. In the right column they lie on the black analytical curve.

At 1.49–3.56 mm wall thickness the analytical deflection falls from
1.518 to 0.831 mm. A and D stay flat as expected. B tracks most of the
change and C lies on the analytical curve. F changes only from 0.485 to
0.477 mm even though its inputs contain the relevant information.
The three F runs change by −0.011, +0.007 and −0.018 mm respectively.
All three miss most of the real 0.687 mm drop. The flat mean is not
an artifact of averaging steep curves with opposite slopes.

## Why might the network using section properties (F) struggle?

Every beam is hollow, so a hollow/solid indicator would be constant.
D has no input that changes with wall thickness. E sees thickness directly.
For F, only I changes because c = h/2 is fixed within a design.

The networks standardize each input using its training mean and standard
deviation. Subtracting the mean cancels when comparing two walls, so the
change in a standardized input is its raw change divided by its training SD.

| Span from thinnest to thickest wall | Thickness (E) | Inertia (F) |
| --- | ---: | ---: |
| Example beam, in training SDs | 0.847 | 0.024 |
| Median across 200 validation designs, in training SDs | 0.712 | 0.006 |
| Number of designs spanning less than 0.1 training SD | 0 | 161 |

Across designs the median drop in deflection is 37.8%. F often needs to
produce a substantial output change from a tiny input change. Standardizing
preserves the information, but the network still has to learn the steep
dependence on small I. C takes logs of inputs and targets, so the reciprocal
dependence becomes a constant slope of −1. A controlled comparison changing
only the network’s inertia input to log(I) could test the scaling hypothesis.

## How much error is unavoidable without thickness?

A and D must give one prediction per design. For each target, the mean of
the five responses minimizes the sum of squared errors within that design.
We subtract each design’s mean from its five responses, square the differences
and average over all 1,000 validation rows.

| Predictor | Deflection MSE (mm²) | Stress MSE (MPa²) |
| --- | ---: | ---: |
| Minimum without thickness | 3.184 | 100.58 |
| Log-linear (A) | 3.371 | 106.83 |
| Neural network (D), mean over three seeds | 10.171 | 215.05 |

The minimum accounts for **94.5% of A’s deflection MSE and 94.2% of its
stress MSE**. For D, the corresponding shares are **31.3% and 46.8%**.
Missing thickness explains nearly all of A’s error. D also makes substantial
errors predicting the design means.

This minimum uses the observed validation responses to calculate each
design’s mean. It bounds performance on these five sampled walls per design.
It does not estimate how accurately a trained model can predict the mean
for a new design.
