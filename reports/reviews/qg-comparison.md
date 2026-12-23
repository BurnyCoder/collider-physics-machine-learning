# QG follow-up · Same-width baseline and an external simulation

**23 December 2026 · Independent review supplement**

[Pre-fit comparison plan](qg-comparison-plan.md) · [External evaluation plan](generator-plan.md) · [Original study review](independent-review.md) · [Run matrix](../runs.md)

## Assessment

<!-- BEGIN finding -->
On 200,000 Pythia jets, raw log loss was 0.370976 for M4a and 0.370019 for the fresh same-width slim model. M4a minus slim was +0.000957 [+0.000538, +0.001411] nats per jet. The lower observed loss for slim contradicts the directional prediction. Both endpoints favor slim. Applying the same M4a weights to 200,000 Herwig jets changed raw loss by +0.239453 [+0.234955, +0.243910] nats relative to Pythia. The lower observed loss for Pythia agrees with the directional prediction. Both endpoints favor Pythia. The slim Herwig evaluation is pending. Brackets show pointwise 95% resampling intervals for fixed classifiers. They exclude training and simulation uncertainty.
<!-- END finding -->

The omission of a trained local QG comparator in the original submission prevents a within-study comparison on this task. The [original M4a scores](../../results/t1_m4a_qg_exp_muon_reg_s42.json) and the [partial B5a history](../experiments/t1_b5a_qg_exp_muon_reg_s42/experiment.md) were visible when the new comparison was specified. The two follow-ups address how the same-width models compare and how well the **same frozen weights** work on different simulations. Neither answers the [registered](../preregistration.md) multi-seed or single-component questions.

The [additional diagnostic plan](paired-diagnostics-plan.md) covers matched readouts, a double-precision joint boost and paired ranges for Brier and expected calibration error (ECE) using the existing draws. The original decisions stay fixed. ECE resampling spread is descriptive because [binning can bias this estimate](https://proceedings.mlr.press/v151/roelofs22a.html).

<!-- BEGIN status -->
**QG follow-up** · 3/4 stages archived, 1 outstanding. [Protocol](qg-comparison-plan.md) · [Generator test](generator-plan.md) · [Evidence](qg-comparison.md). The original B5a run stays paused.

| Stage | Elapsed or estimate | Resources or constraint |
| --- | ---: | ---: |
| New slim fit on Pythia | 4.28 h | 1.68 GiB peak allocation, 3.04 GiB max sampled reservation, sampled maxima of 27.6 GiB host RAM and 71.7% host CPU. Whole GPU at 501/501 training logs had median activity 31% and maximum sampled memory use 5.18 GiB. |
| Slim on Pythia, one selected state | 3.3 min | 0.33 GiB peak allocation |
| M4a on Herwig | 1.5 min | 0.53 GiB peak allocation, 23.6 GiB host RAM |
| Slim on Herwig | Pending | No adaptation |

An app restart interrupted training before the first validation. The last logged step was 2,400 after 392.91 training seconds. Replaying from initialization matched all 9 checked fields in all 13 log entries at recorded precision. The interrupted time is additional. This is one initialization. [Interruption and replay](qg-precheckpoint.md)

Through validation at update 25,000 of 100,000 in the fresh QG baseline (prior), median whole-GPU activity was 75% at 1,989 regular samples versus 30% at 126 optimizer logs. The two schedules observe different parts of the workload. Memory is in GiB. The table gives mean GPU activity, CPU and RAM. CPU and RAM cover the model process and the whole host. GPU use includes other processes. The observation span omits startup or shutdown time outside sampling. For the Pythia assessment, direct sampling of the interpreter began partway through validation. The observation window includes bootstrap calculations. [Timing, hardware and validation scores](../experiments/resource-use.md)

| Observed windows | Samples | Span (min) | GPU busy | VRAM mean / max | CPU process / host | RAM process / host |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Interrupted QG attempt · prior](../../results/resources/qg-interrupted.json.gz) | 117 | 3.9 | 75.5% | 3.59 / 3.89 | 30.0% / 61.5% | 4.96 / 26.20 |
| QG training · prior [start](../../results/resources/qg-start.json.gz) + [rest](../../results/resources/qg-rest.json.gz) | 7,705 | 257.4 | 77.5% | 4.81 / 5.18 | 32.1% / 48.6% | 3.78 / 24.96 |
| [QG assessment · prior](../../results/resources/qg-eval.json.gz) | 140 | 4.6 | 38.4% | 2.87 / 3.21 | 20.7% / 34.8% | 3.79 / 25.22 |
| [M4a transfer · ours](../../results/resources/qg-m4a.json.gz) | 100 | 3.3 | 36.3% | 3.09 / 4.69 | 16.2% / 28.5% | 1.89 / 23.36 |

The stage timer for Herwig measures input loading, checks and prediction. It excludes Pythia replay and bootstrap calculations. The separate observation windows can include both. The Pythia assessment timer includes validation, test prediction and diagnostics through readout fitting. The paired analysis follows that timer. Host totals cover all processes. Local hardware, no cloud charge. Energy and monetary cost on the host were not measured.
<!-- END status -->

## Which jets enter the comparison?

[Komiske, Metodiev and Thaler](https://doi.org/10.5281/zenodo.3164691) provide the light-flavor Pythia sample. We use files 0–15 for training, 16–17 for validation and 18–19 for testing. [Pathak, Komiske, Metodiev and Schwartz](https://doi.org/10.5281/zenodo.3066475) provide the analogous Herwig sample. Only files 18–19 without `withbc` enter the external evaluation. These assignments are local. Matching file numbers across generators imply no event pairing. The simulated parton recoiling against a Z defines the label. [Gras et al.](https://arxiv.org/pdf/1704.03878) explain why quark and gluon labels depend on the process and definition. Excluding charm and bottom at hard generation does not remove all heavy-flavor particles produced later.

![Raw multiplicities before truncation](../../assets/figures/qg_counts.png)

<!-- BEGIN inputs -->
| Test generator | All | Kept | >128 | Gluon mean / median | Quark mean / median | Count AUC | pT range (GeV) | Outside | Max abs(y) | At or above 1.7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pythia | 200,000 | 200,000 | 7 | 53.185 / 52 | 33.471 / 31 | 0.839723 | 500.0005 to 549.9999 | 0 | 1.700207 | 3 |
| Herwig | 200,000 | 200,000 | 7 | 48.634 / 47 | 33.398 / 31 | 0.789509 | 500.0001 to 549.9999 | 0 | 1.700367 | 1 |

Ranges and exceedances use all constituents in the massless reconstruction. A few reconstructed rapidities cross the nominal generator boundary. The reconstructed four-vectors need not equal the original massive inputs to clustering. We applied no further cuts. Counts describe particles before truncation. Count AUC ranks the retained jets by the negative count after truncation, breaking ties with half credit. This comparison alone cannot establish what features the classifiers use.

| Momentum check | Within Herwig | Train matches | Val matches | Test matches | Herwig retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| exact | 0 | 0 | 0 | 0 | 200,000 |
| rounded | 0 | 0 | 0 | 0 | 200,000 |
| capped_exact | 0 | 0 | 0 | 0 | 200,000 |
| capped_rounded | 0 | 0 | 0 | 0 | 200,000 |

Identity checks ignore particle IDs. The full rule takes the union of exclusions across these checks. No row match under these definitions would still leave possible correlations through shared events.
<!-- END inputs -->

[Data and preprocessing](../../docs/datasets.md) · [All file checks and counts](../../results/qg_followup/herwig_inputs.json) · [Reconstruct the masks](../../src/collider_ml/evaluation/generator_inputs.py) · [Input definitions and attribution](../../results/qg_followup/README.md)

## Same-width Pythia comparison

We keep [M4a](../../configs/t1_m4a_qg_exp.yaml) fixed. For the new run the [B5a YAML](../../configs/t1_b5a_qg_exp.yaml) gives the underlying [L-GATr-slim](https://github.com/heidelberg-hepml/lgatr) a fresh training start under a new ID. Both use a global token, the same references and input channels and the same widths. M4a additionally has scalar–vector coupling and the rest-frame pair term. See the [architecture and optimizer](../../docs/architecture.md). We chose the unchanged training settings to compare at equal updates, including regularization and effective batch size. There was no follow-up tuning. A common integer seed does not align all random draws across architectures. Compute, parameter count and the code used historically can differ.

The primary descriptive contrast is **M4a minus slim** in uncalibrated mean test log loss. Smaller is better. Accuracy is a fraction. AUC measures ranking, and R50 and R30 estimate inverse gluon efficiencies at interpolated quark efficiencies on each test sample. NLL is mean negative log likelihood in nats. T denotes a fixed validation temperature. ECE is the frequency-weighted average of absolute gaps between mean predicted-class confidence and accuracy across 15 equal-width confidence bins. Here confidence is the larger of the two predicted probabilities. Brier is mean squared error for quark probability. See the [score definitions](../standardized-methods-review.md) and [independent implementation](../../src/collider_ml/evaluation/evidence.py).

<!-- BEGIN pythia -->
The slim model had 2,031,202 parameters (2,014,786 trainable) against 2,327,860 in M4a. Its original YAML display name is a historical description. At seed 42, all 12,800,000 visits correspond to 8 complete permutations. The first unrounded maximum AUC on the 64,000-jet validation prefix was 0.91310424 at step 95,000 of 100,000. Checkpoint resumes at steps none.

[Fit and telemetry](../../results/qg_followup/fit.json) · [Row order and logits](../../results/qg_followup/trajectory.npz) · [Code at fit](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/bc10096241620177e6103325a7f476c589f97310) · [Weights](https://huggingface.co/BurnyCoder/collider-ml-qg-slim-followup-s42) · [Selected examples and trajectory](../experiments/qg_slim_followup_s42/experiment.md)

![Training progress and the full validation selection grid](../../assets/figures/qg_fit.png)

On a fresh evaluation of the same selected weights batched across full validation, the prefix AUC was 0.91310405. There were 0 changed decisions compared with selection-time scores and a maximum absolute probability difference of 0.00266. The independent full-validation inverse-temperature optimization gave T = 1.039217. Reported scores use the original validation fits below.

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

| Analytic check | Raw loss Δ | SE | Normal 95% interval |
| --- | ---: | ---: | ---: |
| M4a − slim | +0.000957 | 0.000224 | [+0.000518, +0.001396] |

Each difference subtracts slim from M4a. Accuracy is a fraction within the named class.

| Label | Jets | M4a loss | Slim loss | Raw loss Δ | M4a acc. | Slim acc. | Accuracy Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gluon | 100,000 | 0.355200 | 0.356410 | -0.001210 | 0.861370 | 0.861420 | -0.000050 |
| Quark | 100,000 | 0.386752 | 0.383627 | +0.003125 | 0.824660 | 0.824760 | -0.000100 |

Only M4a was correct on 2,371 jets. Only slim was correct on 2,386. Examples are the first four jets from each simulation class in original order within class. Mass and constituent count use the capped input.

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

The rows below use the same test prefix. A joint boost transforms all four-vectors, including reference vectors. Holding references fixed changes the problem. A flip is a jet whose binary decision changed for at least one tested boost.

| Transformation | Jets | Distinct flips | Max absolute ΔP(quark) |
| --- | ---: | ---: | ---: |
| Joint FP32 | 1,024 | 2 | 0.0712538 |
| Fixed references FP32 | 1,024 | 272 | 0.777841 |
| Joint FP64 | 1,024 | 0 | 4.66119e-10 |

The slim wrapper returns one scalar representation for both feature labels. Its 9 readouts use the [original target definitions](probe-check-plan.md). The [CPU replay](../../src/collider_ml/evaluation/qg_diagnostics.py) checks the marginal bootstrap summaries against the paired calculation, refits the readouts, recomputes mass diagnostics and checks the boost sweeps. None selected weights.

[Raw predictions](../../results/qg_followup/predictions.npz) · [Readout features and boost logits](../../results/qg_followup/diagnostics.npz) · [Recorded diagnostics](../../results/qg_followup/assessment.json) · [Paired results](../../results/qg_followup/comparison.json) · [All paired resamples](../../results/qg_followup/draws.npz)
<!-- END pythia -->

## External evaluation

The primary prediction for M4a is a positive change in mean raw log loss from Pythia to Herwig. We preserve the fitted Pythia validation temperatures and choose no model, operating point or calibration using Herwig. The test addresses generator dependence for a particular label definition, kinematic range and pair of releases. [Butter et al.](https://arxiv.org/pdf/2212.10493) studied the same generator pair with different taggers. Varying the test generator with the trained model fixed answers a different question from training on different simulations and evaluating on a common sample, as discussed by [Aguilar-Saavedra](https://arxiv.org/pdf/2201.11143).

<!-- BEGIN external -->
![Raw losses in each simulation and transfer of validation cuts](../../assets/figures/qg_transfer.png)

Used 2,000 stratified draws per sample with seeds 42 and 20261224 for Pythia and Herwig respectively. We pair by row within a simulation. The difference of gaps is the Herwig M4a-minus-slim contrast minus the Pythia contrast. It uses independent samples across simulations.

**M4a** · Both logits matched exactly on 400,000 Pythia validation and test rows before external scoring. [Release](https://huggingface.co/BurnyCoder/collider-ml-t1-m4a-qg-exp-muon-reg-s42/tree/bb44f756683371bc8a7bd8c8006e7dfe4fba1bd8) · [Receipt](../../results/qg_followup/herwig_m4a.json) · [Herwig predictions](../../results/qg_followup/herwig_m4a.npz) · [Estimates](../../results/qg_followup/generator_m4a.json) · [Draws](../../results/qg_followup/generator_m4a_draws.npz)

| Herwig | Accuracy | AUC | NLL | NLL(T) | R50 | R30 | T | Brier | ECE | ECE(T) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M4a | 0.713760 | 0.809190 | 0.610429 | 0.596302 | 12.92 | 39.11 | 1.078389 | 0.200418 | 0.102902 | 0.091409 |

| Contrast | Accuracy | AUC | NLL | NLL(T) | R50 | R30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pythia · M4a | +0.843015 [+0.841535, +0.844605] | +0.914528 [+0.913312, +0.915744] | +0.370976 [+0.368205, +0.373683] | +0.370205 [+0.367623, +0.372725] | +41.88 [+40.19, +43.80] | +105.15 [+98.23, +112.24] |
| Herwig · M4a | +0.713760 [+0.711920, +0.715735] | +0.809190 [+0.807301, +0.811069] | +0.610429 [+0.607012, +0.613913] | +0.596302 [+0.593119, +0.599521] | +12.92 [+12.60, +13.26] | +39.11 [+37.48, +40.75] |
| Herwig − Pythia · M4a | -0.129255 [-0.131820, -0.126705] | -0.105338 [-0.107603, -0.103042] | +0.239453 [+0.234955, +0.243910] | +0.226097 [+0.221928, +0.230239] | -28.95 [-30.90, -27.26] | -66.04 [-73.14, -58.93] |

| Contrast | Brier | ECE | ECE(T) |
| --- | ---: | ---: | ---: |
| Pythia · M4a | +0.114686 [+0.113708, +0.115619] | +0.011986 [+0.010617, +0.013487] | +0.003101 [+0.002431, +0.004792] |
| Herwig · M4a | +0.200418 [+0.199246, +0.201596] | +0.102902 [+0.101144, +0.104901] | +0.091409 [+0.089646, +0.093417] |
| Herwig − Pythia · M4a | +0.085733 [+0.084174, +0.087296] | +0.090916 [+0.088563, +0.093524] | +0.088308 [+0.085713, +0.090240] |

| Analytic check | Raw loss or gap | SE | Normal 95% interval |
| --- | ---: | ---: | ---: |
| Pythia · M4a | +0.370976 | 0.001404 | [+0.368224, +0.373728] |
| Herwig · M4a | +0.610429 | 0.001754 | [+0.606991, +0.613867] |
| Herwig − Pythia · M4a | +0.239453 | 0.002247 | [+0.235049, +0.243856] |

| Domain | Model or contrast | Gluon loss | Quark loss |
| --- | ---: | ---: | ---: |
| Pythia | M4a | 0.355200 | 0.386752 |
| Herwig | M4a | 0.826945 | 0.393913 |

### What happens to a fixed numerical threshold?

Use the validation score at the target descending quark rank, including all ties. The score is the quark logit minus the gluon logit. Pass counts and pointwise 95% Wilson intervals condition on the chosen threshold. These rates can differ from efficiencies at interpolated points on each test ROC curve.

| Model | Target | Cut | Val quarks | Test | Quark pass | Gluon pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M4a | 50% | 2.4013417 | 50,000/100,000 | Pythia | 49,427/100,000 · 49.427% [49.117%, 49.737%] | 2,330/100,000 · 2.330% [2.238%, 2.425%] |
| M4a | 50% | 2.4013417 | 50,000/100,000 | Herwig | 48,690/100,000 · 48.690% [48.380%, 49.000%] | 7,208/100,000 · 7.208% [7.049%, 7.370%] |
| M4a | 30% | 3.2074227 | 30,000/100,000 | Pythia | 29,699/100,000 · 29.699% [29.417%, 29.983%] | 931/100,000 · 0.931% [0.873%, 0.992%] |
| M4a | 30% | 3.2074227 | 30,000/100,000 | Herwig | 28,985/100,000 · 28.985% [28.705%, 29.267%] | 2,413/100,000 · 2.413% [2.320%, 2.510%] |

The first four retained examples of each Herwig class in file order. Counts are before truncation, mass is from capped massless four-vectors, probabilities are raw.

| Source row | Simulation label | Constituents | Mass (GeV) | M4a P(quark) |
| --- | ---: | ---: | ---: | ---: |
| 0 | Quark | 36 | 77.08 | 0.847539 |
| 1 | Quark | 17 | 8.62 | 0.961154 |
| 2 | Quark | 26 | 34.14 | 0.803634 |
| 3 | Quark | 61 | 79.50 | 0.710503 |
| 4 | Gluon | 29 | 26.71 | 0.894773 |
| 7 | Gluon | 50 | 32.52 | 0.339717 |
| 9 | Gluon | 51 | 69.29 | 0.474639 |
| 13 | Gluon | 39 | 61.47 | 0.835128 |
<!-- END external -->

## Uncertainty and interpretation

Within a test sample, let $d_i$ be a jet's raw loss or the difference of the two models' losses. With fixed class counts $n_c$ and sample variances $s_c^2$ of $d_i$, the estimated variance of its mean is $\sum_c n_c s_c^2 / (\sum_c n_c)^2$. Independent generators contribute additive variances. We use normal intervals for this check and report the percentile intervals of the [planned stratified bootstrap](generator-plan.md) separately. Each loss contrast is an average over the observed class proportions. The sign of a raw loss difference can disagree with the sign expected from ranking or accuracy. The decision follows the specified raw loss, irrespective of the other metrics.

All intervals are pointwise. Testing multiple outcomes and highlighting the most favorable would invalidate a confirmatory reading. The same jets, software and trained models recur across calculations. The comparisons omit correlations from possible related events, fit variation, historical search and uncertainty about which simulation is closer to data. Differences could reflect particle categories, detector-independent kinematics, multiplicity or several aspects of showering and hadronization. There is no unique causal attribution or detector validation. The [failed shuffled-label check on Top](validation-controls.md) remains relevant to the broader reliability assessment.

[Reproduction commands](../../docs/reproducibility.md) · [Model comparison](../../src/collider_ml/evaluation/qg_followup.py) · [Generator contrasts](../../src/collider_ml/evaluation/generator.py) · [Inference receipt checks](../../src/collider_ml/evaluation/generator_records.py)
