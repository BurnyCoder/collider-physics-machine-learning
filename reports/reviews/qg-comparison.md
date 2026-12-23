# QG follow-up · Same-width baseline and an external simulation

**23 December 2026 · Independent review supplement**

[Pre-fit comparison plan](qg-comparison-plan.md) · [External evaluation plan](generator-plan.md) · [Original study review](independent-review.md) · [Run matrix](../runs.md)

## Assessment

<!-- BEGIN finding -->
The new slim fit completed 100,000 updates. Step 95,000 had the highest validation AUC (0.913104). Frozen test assessment pending. External predictions on Herwig are pending.
<!-- END finding -->

The omission of a trained local QG comparator in the original submission prevents a within-study comparison on this task. The [original M4a scores](../../results/t1_m4a_qg_exp_muon_reg_s42.json) and the [partial B5a history](../experiments/t1_b5a_qg_exp_muon_reg_s42/experiment.md) were visible when the new comparison was specified. The two follow-ups address how the same-width models compare and how well the **same frozen weights** work on different simulations. Neither answers the [registered](../preregistration.md) multi-seed or single-component questions.

The [additional diagnostic plan](paired-diagnostics-plan.md) covers matched readouts, a double-precision joint boost and paired ranges for Brier and expected calibration error (ECE) using the existing draws. The original decisions stay fixed. ECE resampling spread is descriptive because [binning can bias this estimate](https://proceedings.mlr.press/v151/roelofs22a.html).

<!-- BEGIN status -->
**QG follow-up** · 1/4 stages archived, 3 outstanding. [Protocol](qg-comparison-plan.md) · [Generator test](generator-plan.md) · [Evidence](qg-comparison.md). The original B5a run stays paused.

| Stage | Elapsed or estimate | Resources or constraint |
| --- | ---: | ---: |
| New slim fit on Pythia | 4.28 h | 1.68 GiB peak allocation, 3.04 GiB max sampled reservation, sampled maxima of 27.6 GiB host RAM and 71.7% host CPU. Whole GPU at 501/501 training logs had median activity 31% and maximum sampled memory use 5.18 GiB. |
| Slim on Pythia, one selected state | Pending | Freeze and publish first |
| M4a on Herwig | Pending | No adaptation |
| Slim on Herwig | Pending | No adaptation |

An app restart interrupted training before the first validation. The last logged step was 2,400 after 392.91 training seconds. Replaying from initialization matched all 9 checked fields in all 13 log entries at recorded precision. The interrupted time is additional. This is one initialization. [Interruption and replay](qg-precheckpoint.md)

Through validation at update 25,000 of 100,000 in the fresh QG baseline (prior), median whole-GPU activity was 75% at 1,989 regular samples versus 30% at 126 optimizer logs. The two schedules observe different parts of the workload. Memory is in GiB. The table gives mean GPU activity, CPU and RAM. CPU and RAM cover the model process and the whole host. GPU use includes other processes. The observation span omits startup or shutdown time outside sampling. [Timing, hardware and validation scores](../experiments/resource-use.md)

| Observed windows | Samples | Span (min) | GPU busy | VRAM mean / max | CPU process / host | RAM process / host |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Interrupted QG attempt · prior](../../results/resources/qg-interrupted.json.gz) | 117 | 3.9 | 75.5% | 3.59 / 3.89 | 30.0% / 61.5% | 4.96 / 26.20 |
| QG training · prior [start](../../results/resources/qg-start.json.gz) + [rest](../../results/resources/qg-rest.json.gz) | 7,705 | 257.4 | 77.5% | 4.81 / 5.18 | 32.1% / 48.6% | 3.78 / 24.96 |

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
<!-- END pythia -->

## External evaluation

The primary prediction for M4a is a positive change in mean raw log loss from Pythia to Herwig. We preserve the fitted Pythia validation temperatures and choose no model, operating point or calibration using Herwig. The test addresses generator dependence for a particular label definition, kinematic range and pair of releases. [Butter et al.](https://arxiv.org/pdf/2212.10493) studied the same generator pair with different taggers. Varying the test generator with the trained model fixed answers a different question from training on different simulations and evaluating on a common sample, as discussed by [Aguilar-Saavedra](https://arxiv.org/pdf/2201.11143).

<!-- BEGIN external -->
No external score yet. The input comparison above uses labels and particle counts only.
<!-- END external -->

## Uncertainty and interpretation

Within a test sample, let $d_i$ be a jet's raw loss or the difference of the two models' losses. With fixed class counts $n_c$ and sample variances $s_c^2$ of $d_i$, the estimated variance of its mean is $\sum_c n_c s_c^2 / (\sum_c n_c)^2$. Independent generators contribute additive variances. We use normal intervals for this check and report the percentile intervals of the [planned stratified bootstrap](generator-plan.md) separately. Each loss contrast is an average over the observed class proportions. The sign of a raw loss difference can disagree with the sign expected from ranking or accuracy. The decision follows the specified raw loss, irrespective of the other metrics.

All intervals are pointwise. Testing multiple outcomes and highlighting the most favorable would invalidate a confirmatory reading. The same jets, software and trained models recur across calculations. The comparisons omit correlations from possible related events, fit variation, historical search and uncertainty about which simulation is closer to data. Differences could reflect particle categories, detector-independent kinematics, multiplicity or several aspects of showering and hadronization. There is no unique causal attribution or detector validation. The [failed shuffled-label check on Top](validation-controls.md) remains relevant to the broader reliability assessment.

[Reproduction commands](../../docs/reproducibility.md) · [Model comparison](../../src/collider_ml/evaluation/qg_followup.py) · [Generator contrasts](../../src/collider_ml/evaluation/generator.py) · [Inference receipt checks](../../src/collider_ml/evaluation/generator_records.py)
