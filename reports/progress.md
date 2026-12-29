# Study status

## Stopping point

**29 December 2026.** The [independent review](reviews/independent-2026-12-29.md) includes [CPU validation predictions](../results/_validation_sample.json). Scores exceeded the declared tolerance on some examples even though class decisions agreed. Both partial coupling-only attempts remain separate. No training was resumed. The schedules below are historical.

**27 December 2026.** The [CPU audit](reviews/cpu-audit.md) uses saved evidence and leaves training on hold. The [partial log](../results/_partial_top.json) updates the earlier plan below. The [matrix](runs.md) distinguishes training progress from validation and test evidence. The [independent calculations](reviews/cpu-metrics.md) and [hypothesis assessment](reviews/cpu-protocol.md) add no new training measurements or predictions.

### Historical schedule

**24 December 2026 · Early Top 2×2 factorial study complete and Hub-verified (`32/32` cells, `8/8` seed blocks); preparing full-horizon single-factor ablations.** Both the [QG follow-up](reviews/qg-comparison.md) and the validation-only [early Top factorial study](reviews/early-factorial.md) are complete, published to Hugging Face, and independently verified (`verify_factorial_inputs.py`, `verify_factorial_truth.py`, `audit_factorial.py`, `verify_factorial_scores.py`, Hub-pinned CUDA replay at `93e3ed2d003ca22663f51c53bbda84fbd27ea893` matching `1,024,000/1,024,000` validation logits with `0` flips, and [independent Review Pass 8](reviews/review-08-early-factorial.md)). The historical paused checkpoints (`M1`, `B5a`) remain untouched.

The [validation layout diagnostic](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/54299ab545be2f4bcd497f334d4aac2119028e32/reports/reviews/validation-layout-plan.md) remains separate on its development branch with fixed [selected cases](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/54299ab545be2f4bcd497f334d4aac2119028e32/results/qg_followup/layout.json) and no controlled predictions run yet.

<!-- BEGIN current -->
**Original study** · **8 test evaluations** (7 Top, 1 QG), **7 released checkpoints**, and **2 paused fits**. C1b reuses a model. The observed benchmark training seed is 42. No registered multi-seed test is complete. The original queue is paused.

**Full-length ablations.** The [first A3-Reg trace](../results/_partial_top.json) ends at training step 15,000. Its last logged validation was at step 10,000. The separate attempt [`t1_a3_reg_followup_s42`](../results/_partial_top_followup.json) ends at training step 3,400 with no logged validation. A1-Reg has a [protocol](reviews/full-ablation-plan.md) but no archived fit. No frozen test result exists for either ablation. The early factorial study is separate.
<!-- END current -->

The original training queue remains on hold. M2v3 has better observed ranking and lower log loss than B1 and B2. The [larger resampling calculation](reviews/precision.md) also resolves a positive conditional R50 difference against B2. R30 and both rejection comparisons against B1 remain uncertain. The original M4a study lacked a completed local QG comparator. See the [separate follow-up](reviews/qg-comparison.md). C1a fails the registered control criterion, and Top has split overlap. [All scores and intervals](summary.md) · [Independent review](reviews/independent-review.md)

The [readout check](reviews/probe-sensitivity.md) uses existing representations. The [ablation protocol](reviews/ablation-plan.md) adds validation-only interventions on fixed classifiers. Both are implementation checks. Neither changes the original checkpoint selections or completes a registered training contrast.

## Review experiments on 23 December 2026

The original training queue remains paused. The supplemental work has a separate denominator for each question.

- **Verification** covers the original evaluation cohort below. The [shuffled-label follow-up](reviews/validation-controls.md), [alternative probe targets](reviews/probe-sensitivity.md) and [sampling sensitivity](reviews/precision.md) have complete records. This leaves the historical shuffled-target anomaly unresolved.
- **Fixed networks** use [validation-only interventions](reviews/ablations.md) in M2v3, M2v2, C1a and M4a. The table below counts complete published model records. Inference and verification of each new record precede upload.
- **QG comparison** uses a [fresh same-width slim fit](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/58ff3a6/reports/reviews/qg-comparison-plan.md), one frozen assessment on Pythia and a [separate evaluation of both classifiers on Herwig](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/0f06fc6/reports/reviews/generator-plan.md). The earlier B5a checkpoint stays untouched.
- **Early learning on Top** has a separate [validation-only factorial design](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/f268364/reports/reviews/early-factorial-plan.md) with both additions, each alone and neither within each seed. The fixed endpoint differs from the original full training horizon. Only a complete matrix permits the planned tests.

Each published phase includes its measured runtime where available. Hardware readings distinguish peak tensor allocation, sampled reservation and whole-host CPU and RAM. New training records also include [device-wide snapshots](../docs/reproducibility.md#reading-the-training-monitor) when the driver supports them. Host electricity costs are unmeasured.

The [restart check](../tests/test_qg_fit.py) recovered the same synthetic CPU and CUDA training trajectories after isolating graph warm-up from the dropout generator. See the [failure and correction](../docs/reproducibility.md#training-evaluation-and-restart). The [end-to-end test](../tests/test_pipeline_smoke.py) also checks that a surviving prediction archive blocks repeated evaluation before a retry can change training state.


**Reproduction and implementation checks.** A [clean public checkout](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/07fbdd6) with no private inputs or CUDA access reproduced the [paired comparisons](reviews/direct-comparisons.md) from both panels and the [restricted permutation calculations](reviews/control-ranking.md). A full [rebuild](../scripts/regenerate_all.py) including the paper left no Git differences. The [graph input tests](../tests/test_graph_inputs.py) also exposed a missing synchronization before synthetic training warm-up. [Scope of the correction](../docs/reproducibility.md#training-evaluation-and-restart)

**Additional Top matches.** The [source checks](reviews/top-source-overlap.md) find shared simulated top momenta beyond identical inputs. The validation and test filters on original outputs are sensitivity checks. The [standing comparison](summary.md) retains the full and whole-input-filtered results. An [independent implementation](../scripts/verify_truth_groups.py) verifies the new matches, metrics and conditional errors.

## What is available

- [Archived validation and test outputs](../results/frozen/README.md), source reconstruction, recalculated metrics, corrected feature-shuffle diagnostics and measured training logs.
- [Run matrix](runs.md), including paused M1 and B5a, model recipes and unresolved requirements for the pretrained branch.
- [Experiment records](experiments/experiments.md), [paper](paper.pdf), [interactive explorer](https://burnycoder.github.io/collider-physics-machine-learning/) and [weights](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb).

## Resource record

<!-- BEGIN resources -->
| Fit | Best | Saved | Last log | Resumes | Hours | GPU alloc. | GPU reserved | CPU % | RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [B1](https://huggingface.co/BurnyCoder/collider-ml-t1-b1-top-muon-reg-s42) | 95,000 | 100,000 | 100,000 | — | 4.426 | 1.681 | 3.039 | 17.9 | 26.01 |
| [B2](https://huggingface.co/BurnyCoder/collider-ml-t1-b2-c2-matched-muon-reg-s42) | 100,000 | 100,000 | 100,000 | — | 4.589 | 1.733 | 3.166 | 16.6 | 27.63 |
| [C1a](https://huggingface.co/BurnyCoder/collider-ml-t1-c1a-top-shuffled-s42) | 2,000 | 2,000 | 2,000 | — | 0.132 | 2.229 | 4.531 | 14.7 | 19.68 |
| [C2](https://huggingface.co/BurnyCoder/collider-ml-t1-c2-top-pfn-s42) | 30,000 | 30,000 | 30,000 | — | 0.193 | 0.099 | 0.229 | 61.9 | 19.05 |
| [M2v2](https://huggingface.co/BurnyCoder/collider-ml-t1-m2-c2-top-muon-s42) | 75,000 | 100,000 | 100,400 | 40,000 | 6.115 | 2.246 | 4.559 | 14.6 | 20.90 |
| [M2v3](https://huggingface.co/BurnyCoder/collider-ml-t1-m2-c3-top-muon-reg-s42) | 100,000 | 100,000 | 100,000 | 80,000 | 6.573 | 2.314 | 4.621 | 23.1 | 30.85 |
| [M4a](https://huggingface.co/BurnyCoder/collider-ml-t1-m4a-qg-exp-muon-reg-s42) | 90,000 | 100,000 | 100,000 | — | 5.890 | 2.296 | 4.615 | 42.5 | 27.93 |
| M1 | 50,000 | 50,000 | 50,200 | 2,500, 10,000 | — | 3.484 | 6.982 | 44.7 | 31.14 |
| B5a | 35,000 | 40,000 | 42,600 | — | — | 1.681 | 3.041 | 50.1 | 27.83 |

[Telemetry](../results/_provenance.json) from local runs. Hours are reported elapsed training time, including validation where timed. Dashes indicate no recorded value or no restart. Memory in GiB shows peak PyTorch allocation, maximum sampled GPU reservation and maximum sampled system RAM. CPU is the mean of system samples. These are neither total GPU usage nor dedicated process CPU/RAM. C1b reused M2v2. M1 and B5a are paused. No cloud training charge was reported. The original logs lack electricity, energy, GPU utilization and total search cost measurements.
<!-- END resources -->

The interrupted M1 and B5a states are local training checkpoints. Published weights are for evaluation and exclude optimizer state. [How to reproduce](../docs/reproducibility.md)

## Audit and next decision

The source checks, score replay and publication corrections are separate from the historical experiments. The audit’s [analysis plan](reviews/independent-protocol.md) specifies how it treats the existing results. A confirmatory study still requires disjoint development and evaluation groups, replicated training, fixed comparisons and a prespecified stopping rule. The original queue has no completion date.

<!-- BEGIN supplement -->
Replayed **8 of 8** archived evaluations from pinned parameters. Of 6,049,000 validation and test predictions, 6,049,000 matched both logits exactly and 0 changed the predicted class. Maximum absolute change in class-one probability 0. These counts include the same jets across runs. On M2v3, 0/1,024 jets changed decisions under at least one joint FP32 boost, versus 166/1,024 with fixed lab references. On M4a, 0/1,024 jets changed decisions under at least one joint FP32 boost, versus 198/1,024 with fixed lab references. M2v2 changed class on 3 distinct jets under joint FP32 boosts. The largest absolute probability change under a joint FP32 boost was 0.176 (M2v2). For the same model the FP64 maximum was 7.902e-08. Stable accuracy can hide both probability drift and offsetting class changes. Numerical agreement on a fixed prefix cannot establish exact symmetry. [Release check](reviews/released-weights.md) · [Follow-up protocol](reviews/validation-control-protocol.md)

Validation-only controls have 9 of 9 fits frozen and 9 assessments complete. At training seed 42, 5/5 final AUCs on B fell outside [0.49, 0.51] (range 0.4212 to 0.6489). At permutation seed 1337, 5/5 final AUCs on B fell outside [0.49, 0.51] (range 0.3166 to 0.5810). A selected the earlier state in 6/9 fits. Among these, selection raised B AUC in 6, lowered it in 0 and left it unchanged in 0. Out-of-band ranking recurred with a different shuffled target assignment and the same initialization and input order. The two groups share the first fit. The original C1a failure stands.

On the first optimizer batch, only the shuffled labels matched both logged loss and gradient norm within tolerance in 9/9 fits. Both assignments matched in 0, and the shuffled targets missed at least one tolerance in 0. Replaying the released states on A and B reproduced both logits exactly for 1,728,000 of 1,728,000 predictions with 0 class changes. Jets recur across states. This check cannot certify the targets of every update or the historical fit. [Validation control study](reviews/validation-controls.md)

### Why can shuffled training labels still yield a ranking?

On validation panel B, for 9 of 9 final shuffled-training-label controls, reassigning evaluation labels within mass and particle-count bins gave an average AUC closer to the observed AUC than the unrestricted mean of 0.5. Observed minus expected AUC ranged from -0.010088 to +0.023323. Our original label control C1a still scored 0.573954 against a joint-bin mean of 0.544775 on B. The remaining gap has no unique explanation. This post hoc check cannot rule out leakage. [All assignments and checks](reviews/control-ranking.md)

The validation-only shuffled-label matrix is complete. No more runs are scheduled for that control.

The [paired Top analysis](reviews/direct-comparisons.md) adds comparisons with the adapted Particle Flow Network and the earlier design using saved test predictions. These are exploratory comparisons of fixed fits.

### How stable are the rejection intervals?

With 100,000 paired draws per panel, the M2v3 minus B2 R50 interval is [+3.01, +84.67] on the full sample and [+1.47, +84.06] after filtering. In independent batches of 2,000 draws, the respective lower bounds were positive in 47/50 and 39/50 batches. This measures simulation variability on fixed scores. It cannot resolve uncertainty from the original split, training or adaptive selection. [All endpoints and replication assumptions](reviews/precision.md)

### Which jet properties can a linear model read out?

On 2,000 Top and 2,000 QG test jets, the rank correlations between local and [FastJet (Cacciari et al.)](https://arxiv.org/abs/1111.6097) versions of [Thaler & Van Tilburg’s τ₃/τ₂](https://arxiv.org/abs/1011.2268) were 0.8796 and 0.5751. These observables are sensitive to the definition. Fixed-penalty and control readouts are available for 6 of 6 original taggers with probes.

After excluding repeated jets and matches to earlier splits, a standard [ridge regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) on M2v3 features gave test R² 0.9785 for mass versus 0.9748 from B2 (9,839 jets). For τ₃/τ₂ (1,987 jets), R² was 0.5897 versus 0.6107 using local axes and 0.6152 versus 0.6460 using exclusive kₜ axes from [Cacciari et al.’s FastJet](https://arxiv.org/abs/1111.6097). For M2v3 on this last target, permuting validation targets gave -0.0347 and predicting their mean gave -0.0007. Negative R² means greater squared error than predicting the test mean. The two definitions have different target variances. Recovering a property from features cannot establish that it drives classification.

For M2v3, mass R² was 0.9785 versus 0.0245 after shuffling the validation targets. Of 2,000 further shuffles, 601 gave positive test R² and 88 reached or exceeded that first shuffled value. For B2, mass R² was 0.9748 versus 0.0249 after shuffling the validation targets. Of 2,000 further shuffles, 585 gave positive test R² and 76 reached or exceeded that first shuffled value. These counts describe the effect of reassigning validation targets. They cannot establish that the classification experiment is free of leakage. [Targets and controls](reviews/probe-sensitivity.md)

### What happens if an added component is switched off?

Validation-only interventions cover 4 of 4 eligible classifiers. M2v3 used 397,494 retained validation jets. Turning off each addition separately changed raw log loss by Pair +0.684683, S→V +0.000666, V→S +0.861490 nats per jet. Positive changes mean worse predictions. Removing all three changed 203,780 class decisions. At the same zero logit-difference cut the edited network predicted class one on 0 of 397,494 jets, with AUC 0.900184. Pair is the additive attention bias. S→V and V→S are the extra scalar-to-vector and vector-to-scalar projections. These changes test reliance by fitted networks. Training with the component absent could give different results. [All edits and checks](reviews/ablations.md)

The [interventions](reviews/ablation-plan.md) use 13 validation passes per classifier, including the intact result, two last-block checks, all combinations of removals and three half-strength changes. [Checked](reviews/ablations.md) 52 of 52 passes. Recorded pass time 162.8 min on local hardware. No retraining or cloud billing.

### Quark and gluon jets across simulations

On 200,000 Pythia jets, raw log loss was 0.370976 for M4a and 0.370019 for the fresh same-width slim model. M4a minus slim was +0.000957 [+0.000538, +0.001411] nats per jet. The lower observed loss for slim contradicts the directional prediction. Both endpoints favor slim. Applying the same M4a weights to 200,000 Herwig jets changed raw loss by +0.239453 [+0.234955, +0.243910] nats relative to Pythia. The lower observed loss for Pythia agrees with the directional prediction. Both endpoints favor Pythia. On Herwig, M4a minus slim was +0.006863 [+0.006260, +0.007466] nats. The change in this gap was +0.005906 [+0.005161, +0.006631] nats. Brackets show pointwise 95% resampling intervals for fixed classifiers. They quantify finite-sample variation within the simulations. They omit training variability and uncertainty about the simulators’ agreement with real jets. [Design, data and contrasts](reviews/qg-comparison.md)

**QG follow-up** · 4/4 stages archived, 0 outstanding. [Protocol](reviews/qg-comparison-plan.md) · [Generator test](reviews/generator-plan.md) · [Evidence](reviews/qg-comparison.md). The original B5a run stays paused.

| Stage | Elapsed or estimate | Resources or constraint |
| --- | ---: | ---: |
| New slim fit on Pythia | 4.28 h | 1.68 GiB peak allocation, 3.04 GiB max sampled reservation, sampled maxima of 27.6 GiB host RAM and 71.7% host CPU. Whole GPU at 501/501 training logs had median activity 31% and maximum sampled memory use 5.18 GiB. |
| Slim on Pythia, one selected state | 3.3 min | 0.33 GiB peak allocation |
| M4a on Herwig | 1.5 min | 0.53 GiB peak allocation, 23.6 GiB host RAM |
| Slim on Herwig | 1.0 min | 0.23 GiB peak allocation, 22.6 GiB host RAM |

An app restart interrupted training before the first validation. The last logged step was 2,400 after 392.91 training seconds. Replaying from initialization matched all 9 checked fields in all 13 log entries at recorded precision. The interrupted time is additional. This is one initialization. [Interruption and replay](reviews/qg-precheckpoint.md)

Through validation at update 25,000 of 100,000 in the fresh QG baseline (prior), median whole-GPU activity was 75% at 1,989 regular samples versus 30% at 126 optimizer logs. The two schedules observe different parts of the workload. Memory is in GiB. The table gives mean GPU activity, CPU and RAM. CPU and RAM cover the model process and the whole host. GPU use includes other processes. The observation span omits startup or shutdown time outside sampling. For the Pythia assessment, direct sampling of the interpreter began partway through validation. The observation window includes bootstrap calculations. [Timing, hardware and validation scores](experiments/resource-use.md)

| Observed windows | Samples | Span (min) | GPU busy | VRAM mean / max | CPU process / host | RAM process / host |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Interrupted QG attempt · prior](../results/resources/qg-interrupted.json.gz) | 117 | 3.9 | 75.5% | 3.59 / 3.89 | 30.0% / 61.5% | 4.96 / 26.20 |
| QG training · prior [start](../results/resources/qg-start.json.gz) + [rest](../results/resources/qg-rest.json.gz) | 7,705 | 257.4 | 77.5% | 4.81 / 5.18 | 32.1% / 48.6% | 3.78 / 24.96 |
| [QG assessment · prior](../results/resources/qg-eval.json.gz) | 140 | 4.6 | 38.4% | 2.87 / 3.21 | 20.7% / 34.8% | 3.79 / 25.22 |
| [M4a transfer · ours](../results/resources/qg-m4a.json.gz) | 100 | 3.3 | 36.3% | 3.09 / 4.69 | 16.2% / 28.5% | 1.89 / 23.36 |
| [QG transfer · prior](../results/resources/qg-slim.json.gz) | 187 | 6.2 | 32.4% | 2.98 / 3.48 | 16.9% / 30.1% | 1.60 / 22.95 |
| [Early Top validation replay · all released fits](../results/resources/top-replay.json.gz) | 369 | 12.3 | 68.8% | 3.17 / 4.65 | 5.7% / 17.4% | 1.87 / 18.35 |

The stage timer for Herwig measures input loading, checks and prediction. It excludes Pythia replay and bootstrap calculations. The separate observation windows can include both. The Pythia assessment timer includes validation, test prediction and diagnostics through readout fitting. The paired analysis follows that timer. Host totals cover all processes. Local hardware, no cloud charge. Energy and monetary cost on the host were not measured.

### Early Top training in matched seed blocks

**Early Top training.** 32/32 fits at 2,500 updates, 8 complete seed blocks. The design varies two components during training. The endpoint is validation loss in nats per jet. Lower is better. Our coupling (−0.002928 mean, 7/8 negative among non-ties, Holm p = 0.1406) — direction unresolved. Our pair bias (+0.001666 mean, 1/8 negative among non-ties, Holm p = 0.1406) — direction unresolved, and the mean contradicts the predicted reduction. Interaction (−0.004325 mean, 8/8 negative among non-ties, Holm p = 0.02344) — negative interaction. No mean changes sign on the stricter panel. This does not establish equivalence. The sign tests address consistency across seeds on fixed data. These short fits cannot establish a gain after full training or settle the original hypotheses. Replaying 32 released Top fits reproduced both logits exactly for 1,024,000 of 1,024,000 predictions on the same 32,000 validation jets. 0 decisions changed. [All cells, protocol and limitations](reviews/early-factorial.md)

32/32 validation endpoints retained. 0 remaining. This status changes after verification. It cannot show whether a training process is active. The original queue stays paused. Completed cells took 470.4 minutes through endpoint capture. The highest recorded GPU allocation was 2.31 GiB and sampled host usage reached 18.22 GiB. Local hardware, no cloud charges. Energy was not metered. Latest cell 32. Whole GPU at 14/14 training logs had median activity 34% and maximum sampled memory use 4.47 GiB.
<!-- END supplement -->

[Historical progress and estimates](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05/reports/progress.md) · [Outstanding scientific questions](plan.md)
