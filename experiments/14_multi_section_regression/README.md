# Can one regression describe nine cross-sections?

## Prediction

I expect log-linear regression to work equally well across shapes because they
all use the same physical inputs (E, L, I, F and |c|). I expect raw linear
regression to struggle because it cannot accurately represent how each input
affects the outputs.

## Run from the repository root

```sh
python -m pip install -e ".[solver,data,experiments]"
python -m beam_design.dataset --sections
python -m experiments.14_multi_section_regression.experiment
```

The generator writes the local `data/uniform_sections_tip_load.csv` and
its train, validation and test siblings. The original rectangle files stay
unchanged. Each family contributes 700 training, 200 validation and 100
reserved test rows. Sampling uses seed 0 for the original rectangle generator
and eight child streams of SeedSequence(0) for the other families. Within each
family, the shuffle seed is 42 plus its zero-based position in the table below.

## Controls and sampling

Uniform linear elastic Euler–Bernoulli cantilevers carry a downward point
load at the free end. Draw length (0.1–1 m), load (1–100 N), modulus
(10–200 GPa) and depth (5–100 mm) log-uniformly. Require L/height ≥ 10
and downward tip displacement ≤ 0.1 L. Rejection changes the accepted
distributions. The depth is the outside diameter for circular sections.

Rectangles retain independent log-uniform widths of 5–50 mm. Other
noncircular widths are 0.5–1.5 times depth. Hollow circles use an inside
diameter of 50–85% of outside diameter. For I, C and T shapes, flange
thickness is 8–22% of depth and web thickness is 10–25% of width.
Tubes with rectangular walls, angles and U sections use 8–22% of the
smaller dimension as thickness. Ratios are uniform. Blank dimension fields
indicate parameters absent from that section's constructor.

Use the horizontal centroidal bending axis, with the T flange on top
and the L and U bases at the bottom. Assume shear-center loading to avoid
twist, including for C channels, and brace angles against lateral motion
and twist. The bending moment is greatest at the wall. A negative offset
selects a bottom fiber in compression under this load. Taking magnitudes
preserves the peak stress target and keeps the log inputs positive.

Fit both least-squares models on 6,300 rows. Only L, I, |c|, F and E
enter the models. The raw fit standardizes inputs using training statistics
and converts slopes back to SI. The log fit uses unstandardized natural
logs and exponentiates predictions before evaluation.

## Validation results

### Learned exponents

| Coefficient | Deflection (theoretical) | Deflection (learned) | Stress (theoretical) | Stress (learned) |
| --- | ---: | ---: | ---: | ---: |
| Length, L | 3 | 3 | 1 | 1 |
| Second moment of area, I | −1 | −1 | −1 | −1 |
| Extreme fiber distance, &#124;c&#124; | 0 | 0 | 1 | 1 |
| Force, F | 1 | 1 | 1 | 1 |
| Young's modulus, E | −1 | −1 | 0 | 0 |
| Intercept | −1.098612 | −1.098612 | 0 | 0 |

Both fitted log equations match the analytical exponents and intercepts to
six decimal places. Section identity is not a model input.

### Error by cross-section

The tables use the same 200 validation beams per family (1,800 total).
Maximum relative error is the maximum of the individual absolute errors
divided by their corresponding analytical responses (a dimensionless ratio). Normalized MAE
(NMAE) instead divides the mean absolute error by the mean analytical
response for the family, then multiplies by 100.

**Raw linear regression**

| Family | Deflection MAE (mm) | Stress MAE (MPa) | Deflection max relative | Stress max relative | Deflection NMAE (%) | Stress NMAE (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rectangle | 5.845 | 34.29 | 3290 | 325.6 | 119.7 | 177.9 |
| Circle | 5.727 | 32.18 | 404.1 | 1564 | 103.2 | 92.8 |
| HollowCircle | 5.078 | 26.68 | 997.2 | 1375 | 108.7 | 99.3 |
| HollowRectangle | 5.706 | 34.86 | 4341 | 2754 | 126.2 | 121.9 |
| IBeam | 6.617 | 31.45 | 2588 | 877.6 | 101.7 | 104.2 |
| CChannel | 5.795 | 28.7 | 1581 | 670.3 | 130.1 | 144.8 |
| TSection | 5.707 | 46.71 | 1.308e+04 | 3128 | 106.0 | 83.8 |
| LSection | 6.171 | 50.27 | 1608 | 241.2 | 92.5 | 76.6 |
| UChannel | 4.897 | 35.48 | 1147 | 393.2 | 78.6 | 77.7 |
| Overall | 5.727 | 35.63 | 1.308e+04 | 3128 | 105.5 | 98.2 |

**Log-linear regression**

| Family | Deflection MAE (mm) | Stress MAE (MPa) | Deflection max relative | Stress max relative |
| --- | ---: | ---: | ---: | ---: |
| Rectangle | 9.719e-14 | 1.263e-13 | 3.213e-14 | 1.967e-14 |
| Circle | 1.012e-13 | 2.857e-13 | 3.05e-14 | 2.108e-14 |
| HollowCircle | 8.65e-14 | 2.324e-13 | 3.034e-14 | 2.095e-14 |
| HollowRectangle | 8.74e-14 | 2.5e-13 | 3.102e-14 | 1.973e-14 |
| IBeam | 1.294e-13 | 2.12e-13 | 3.077e-14 | 2.019e-14 |
| CChannel | 8.622e-14 | 1.446e-13 | 2.889e-14 | 1.966e-14 |
| TSection | 9.396e-14 | 5.106e-13 | 3.068e-14 | 2.156e-14 |
| LSection | 1.3e-13 | 5.459e-13 | 3.064e-14 | 2.325e-14 |
| UChannel | 1.265e-13 | 3.823e-13 | 3.079e-14 | 2.027e-14 |
| Overall | 1.043e-13 | 2.989e-13 | 3.213e-14 | 2.325e-14 |

The raw model predicts negative magnitudes for 302 deflections (16.8%)
and 272 peak stresses (15.1%). All log-linear predictions are positive.

### Comparing raw errors with a zero prediction

![Normalized raw regression errors by cross-section and target](../../figures/14_multi_section_regression/section_errors.png)

Both targets are positive magnitudes, so always predicting zero gives an
MAE equal to the family's mean analytical response, or 100% normalized MAE.
The raw model has higher MAE than this baseline for
**seven of nine families for deflection** and **four of nine
for stress**. Each comparison uses all 200 validation beams in that family.

The L-section has the highest absolute stress MAE (50.27 MPa), but the
rectangle has the highest normalized stress MAE (177.9%). The L-section's
mean stress is substantially higher, so an absolute error alone does not
establish that the model performs worse on that family. For deflection,
the I-beam has the highest absolute MAE, while the C-channel has the highest
normalized MAE. The U-channel has the lowest deflection MAE on both
measures. Log-linear errors remain at numerical roundoff across all nine
families.

## Interpretation

For these labels, δ = FL³/(3EI) and σ = FL|c|/I. An I-beam and a
C-channel with identical flange and web dimensions provide a direct check.
Moving the web sideways leaves I and |c| unchanged about this axis. With
the same L, F and E they must have identical responses. Section identity adds
no information conditional on these inputs under the stated assumptions.

The raw fit even predicts some negative magnitudes. A single slope for force
cannot equal L³/(3EI) at every stiffness and length. Very small analytical
responses also amplify relative errors. The log model recovers the powers
to numerical precision.

All nine families appear in training, so these results show how well one
model predicts new beams from familiar families. They leave open whether
the model can predict an unseen shape. Experiment 15 trains on rectangles
alone and checks whether the other shapes fall within the combinations of
L, I, |c|, F and E covered by the training beams. That comparison separates
a new shape from a new combination of physical inputs.
