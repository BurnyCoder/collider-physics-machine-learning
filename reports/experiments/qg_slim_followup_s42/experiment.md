# Same-width slim QG follow-up · `qg_slim_followup_s42`

Pythia light-quark versus gluon tagging with the same input features, widths, update budget and regularization as M4a. We chose the archived B5a recipe to control these settings before training. Starting anew avoids a mixed trajectory across implementations. Model capacity and cost can differ. The [warm-up correction](../../../docs/reproducibility.md#training-evaluation-and-restart) can change the dropout sequence even at the same seed.

On 200,000 Pythia jets, raw log loss was 0.370976 for M4a and 0.370019 for the fresh same-width slim model. M4a minus slim was +0.000957 [+0.000538, +0.001411] nats per jet. The lower observed loss for slim contradicts the directional prediction. Both endpoints favor slim. Applying the same M4a weights to 200,000 Herwig jets changed raw loss by +0.239453 [+0.234955, +0.243910] nats relative to Pythia. The lower observed loss for Pythia agrees with the directional prediction. Both endpoints favor Pythia. On Herwig, M4a minus slim was +0.006863 [+0.006260, +0.007466] nats. The change in this gap was +0.005906 [+0.005161, +0.006631] nats. Brackets show pointwise 95% resampling intervals for fixed classifiers. They quantify finite-sample variation within the simulations. They omit training variability and uncertainty about the simulators’ agreement with real jets.

[Analysis](../../reviews/qg-comparison.md) · [Plan](../../reviews/qg-comparison-plan.md) · [Source YAML](../../../configs/t1_b5a_qg_exp.yaml) · [Learnings](learnings.md) · [Fit](../../../results/qg_followup/fit.json) · [Weights](https://huggingface.co/BurnyCoder/collider-ml-qg-slim-followup-s42)

**QG follow-up** · 4/4 stages archived, 0 outstanding. [Protocol](../../reviews/qg-comparison-plan.md) · [Generator test](../../reviews/generator-plan.md) · [Evidence](../../reviews/qg-comparison.md). The original B5a run stays paused.

| Stage | Elapsed or estimate | Resources or constraint |
| --- | ---: | ---: |
| New slim fit on Pythia | 4.28 h | 1.68 GiB peak allocation, 3.04 GiB max sampled reservation, sampled maxima of 27.6 GiB host RAM and 71.7% host CPU. Whole GPU at 501/501 training logs had median activity 31% and maximum sampled memory use 5.18 GiB. |
| Slim on Pythia, one selected state | 3.3 min | 0.33 GiB peak allocation |
| M4a on Herwig | 1.5 min | 0.53 GiB peak allocation, 23.6 GiB host RAM |
| Slim on Herwig | 1.0 min | 0.23 GiB peak allocation, 22.6 GiB host RAM |

An app restart interrupted training before the first validation. The last logged step was 2,400 after 392.91 training seconds. Replaying from initialization matched all 9 checked fields in all 13 log entries at recorded precision. The interrupted time is additional. This is one initialization. [Interruption and replay](../../reviews/qg-precheckpoint.md)

Through validation at update 25,000 of 100,000 in the fresh QG baseline (prior), median whole-GPU activity was 75% at 1,989 regular samples versus 30% at 126 optimizer logs. The two schedules observe different parts of the workload. Memory is in GiB. The table gives mean GPU activity, CPU and RAM. CPU and RAM cover the model process and the whole host. GPU use includes other processes. The observation span omits startup or shutdown time outside sampling. For the Pythia assessment, direct sampling of the interpreter began partway through validation. The observation window includes bootstrap calculations. [Timing, hardware and validation scores](../../experiments/resource-use.md)

| Observed windows | Samples | Span (min) | GPU busy | VRAM mean / max | CPU process / host | RAM process / host |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Interrupted QG attempt · prior](../../../results/resources/qg-interrupted.json.gz) | 117 | 3.9 | 75.5% | 3.59 / 3.89 | 30.0% / 61.5% | 4.96 / 26.20 |
| QG training · prior [start](../../../results/resources/qg-start.json.gz) + [rest](../../../results/resources/qg-rest.json.gz) | 7,705 | 257.4 | 77.5% | 4.81 / 5.18 | 32.1% / 48.6% | 3.78 / 24.96 |
| [QG assessment · prior](../../../results/resources/qg-eval.json.gz) | 140 | 4.6 | 38.4% | 2.87 / 3.21 | 20.7% / 34.8% | 3.79 / 25.22 |
| [M4a transfer · ours](../../../results/resources/qg-m4a.json.gz) | 100 | 3.3 | 36.3% | 3.09 / 4.69 | 16.2% / 28.5% | 1.89 / 23.36 |
| [QG transfer · prior](../../../results/resources/qg-slim.json.gz) | 187 | 6.2 | 32.4% | 2.98 / 3.48 | 16.9% / 30.1% | 1.60 / 22.95 |
| [Early Top validation replay · all released fits](../../../results/resources/top-replay.json.gz) | 369 | 12.3 | 68.8% | 3.17 / 4.65 | 5.7% / 17.4% | 1.87 / 18.35 |

The stage timer for Herwig measures input loading, checks and prediction. It excludes Pythia replay and bootstrap calculations. The separate observation windows can include both. The Pythia assessment timer includes validation, test prediction and diagnostics through readout fitting. The paired analysis follows that timer. Host totals cover all processes. Local hardware, no cloud charge. Energy and monetary cost on the host were not measured.

## Learning and selection

Of 2,031,202 parameters, 2,014,786 were trainable. For each of 8 passes the recorded order visits each training row once. Select the greatest unrounded ROC AUC on the first 64,000 validation rows, breaking ties toward the earlier step. The winner was step 95,000. The [trace](../../../results/qg_followup/trajectory.npz) preserves each training row index, the training labels and both logits per validation jet and checkpoint.

![Training and validation trajectories](../../../assets/figures/qg_fit.png)

| Step | Logged validation loss | Accuracy | AUC from logits | R50 | R30 | Selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5000 | 0.40654 | 0.82184 | 0.89717355 | 33.14 | 90.33 |  |
| 10000 | 0.38998 | 0.83177 | 0.90561949 | 37.14 | 92.15 |  |
| 15000 | 0.38588 | 0.83466 | 0.90670158 | 37.53 | 92.96 |  |
| 20000 | 0.38528 | 0.83411 | 0.90730848 | 37.93 | 99.31 |  |
| 25000 | 0.38446 | 0.83481 | 0.90784969 | 37.8 | 102.82 |  |
| 30000 | 0.38394 | 0.83594 | 0.90884794 | 38.02 | 99.93 |  |
| 35000 | 0.38157 | 0.83777 | 0.90992740 | 39.48 | 99.62 |  |
| 40000 | 0.38394 | 0.83556 | 0.90918141 | 39.53 | 98.39 |  |
| 45000 | 0.38061 | 0.83716 | 0.90995120 | 39.24 | 98.69 |  |
| 50000 | 0.37846 | 0.83797 | 0.91098187 | 39.43 | 104.84 |  |
| 55000 | 0.38679 | 0.83233 | 0.90932830 | 37.89 | 96.9 |  |
| 60000 | 0.37773 | 0.83852 | 0.91102339 | 39.43 | 103.15 |  |
| 65000 | 0.38016 | 0.8385 | 0.91128660 | 39.77 | 101.51 |  |
| 70000 | 0.37537 | 0.84061 | 0.91225543 | 40.53 | 106.59 |  |
| 75000 | 0.3751 | 0.84109 | 0.91232021 | 39.87 | 102.16 |  |
| 80000 | 0.37409 | 0.84153 | 0.91272209 | 40.89 | 104.5 |  |
| 85000 | 0.37415 | 0.84105 | 0.91275959 | 41.1 | 105.19 |  |
| 90000 | 0.37344 | 0.84167 | 0.91301313 | 40.53 | 104.16 |  |
| 95000 | 0.37317 | 0.84134 | 0.91310424 | 41.47 | 105.88 | yes |
| 100000 | 0.37366 | 0.84108 | 0.91304131 | 40.84 | 106.95 |  |

First four validation jets in each class at the selected step.

| Validation row | Label | Count | Mass (GeV) | Raw P(quark) | Prediction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Gluon | 75 | 47.70 | 0.05886 | Gluon |
| 2 | Quark | 30 | 26.76 | 0.97978 | Quark |
| 1 | Gluon | 55 | 50.87 | 0.08751 | Gluon |
| 3 | Quark | 56 | 47.26 | 0.40409 | Gluon |
| 5 | Gluon | 64 | 32.16 | 0.02302 | Gluon |
| 4 | Quark | 39 | 29.95 | 0.62150 | Quark |
| 6 | Gluon | 45 | 30.63 | 0.04277 | Gluon |
| 8 | Quark | 37 | 23.18 | 0.48996 | Gluon |

## Pythia test

| Pythia | Accuracy | AUC | NLL | NLL(T) | R50 | R30 | T | Brier | ECE | ECE(T) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M4a | 0.843015 | 0.914528 | 0.370976 | 0.370205 | 41.88 | 105.15 | 1.078389 | 0.114686 | 0.011986 | 0.003101 |
| Slim | 0.843090 | 0.914699 | 0.370019 | 0.369864 | 42.00 | 109.29 | 1.039211 | 0.114503 | 0.006288 | 0.002675 |

| Contrast | Accuracy | AUC | NLL | NLL(T) | R50 | R30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M4a − slim | -0.000075 [-0.000760, +0.000580] | -0.000171 [-0.000372, +0.000013] | +0.000957 [+0.000538, +0.001411] | +0.000341 [-0.000046, +0.000752] | -0.12 [-0.96, +0.71] | -4.14 [-7.72, -0.56] |

| Contrast | Brier | ECE | ECE(T) |
| --- | ---: | ---: | ---: |
| M4a − slim | +0.000182 [+0.000020, +0.000351] | +0.005698 [+0.004773, +0.006229] | +0.000427 [-0.001022, +0.001501] |

| Source row | Simulation label | Constituents | Mass (GeV) | M4a P(quark) | Slim P(quark) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Gluon | 79 | 81.79 | 0.111548 | 0.166433 |
| 1 | Quark | 41 | 56.47 | 0.753012 | 0.751735 |
| 3 | Gluon | 56 | 53.85 | 0.539892 | 0.323182 |
| 2 | Quark | 19 | 9.82 | 0.978045 | 0.970090 |
| 5 | Gluon | 59 | 51.11 | 0.034447 | 0.033633 |
| 4 | Quark | 37 | 26.82 | 0.924976 | 0.941377 |
| 7 | Gluon | 80 | 59.70 | 0.048155 | 0.069977 |
| 6 | Quark | 31 | 87.68 | 0.058178 | 0.063510 |

[Both models and intervals](../../reviews/qg-comparison.md) · [All secondary diagnostics](../../../results/qg_followup/assessment.json) · [Method guide](../../standardized-methods-review.md)

## External Herwig test

| Herwig | Accuracy | AUC | NLL | NLL(T) | R50 | R30 | T | Brier | ECE | ECE(T) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M4a | 0.713760 | 0.809190 | 0.610429 | 0.596302 | 12.92 | 39.11 | 1.078389 | 0.200418 | 0.102902 | 0.091409 |
| Slim | 0.713100 | 0.809370 | 0.603566 | 0.596615 | 12.93 | 39.79 | 1.039211 | 0.199314 | 0.098744 | 0.092838 |

| Source row | Simulation label | Constituents | Mass (GeV) | M4a P(quark) | Slim P(quark) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Quark | 36 | 77.08 | 0.847539 | 0.857164 |
| 1 | Quark | 17 | 8.62 | 0.961154 | 0.971071 |
| 2 | Quark | 26 | 34.14 | 0.803634 | 0.840260 |
| 3 | Quark | 61 | 79.50 | 0.710503 | 0.743111 |
| 4 | Gluon | 29 | 26.71 | 0.894773 | 0.906638 |
| 7 | Gluon | 50 | 32.52 | 0.339717 | 0.365249 |
| 9 | Gluon | 51 | 69.29 | 0.474639 | 0.432136 |
| 13 | Gluon | 39 | 61.47 | 0.835128 | 0.829036 |

[Operating points, paired differences and uncertainty](../../reviews/qg-comparison.md#external-evaluation)
