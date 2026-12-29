# Results and verification

**Original study** · **8 test evaluations** (7 Top, 1 QG), **7 released checkpoints**, and **2 paused fits**. C1b reuses a model. The observed benchmark training seed is 42. No registered multi-seed test is complete. The original queue is paused.

[Independent CPU checks](reviews/cpu-audit.md) · [Earlier review](reviews/independent-review.md) · [Score replay](../results/_score_audit.json) · [Inputs](../results/_split_audit.json) · [Training and releases](../results/_provenance.json) · [Methods](standardized-methods-review.md)

## Local results

| Run | Task | Method | Params | Accuracy ↑ | AUC ↑ | NLL ↓ | NLL(T) ↓ | R50 ↑ | R30 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [M2v3](../results/t1_m2_c3_top_muon_reg_s42.json) | Top | Coupled GLU + smooth pair bias | 2,327,284 | 94.295% | 0.987298 | 0.142859 | 0.141886 | 573.62 | 2347.84 |
| [B2](../results/t1_b2_c2_matched_muon_reg_s42.json) | Top | Wider L-GATr-slim | 2,339,042 | 94.168% | 0.986720 | 0.145948 | 0.144969 | 531.35 | 2294.48 |
| [B1](../results/t1_b1_top_muon_reg_s42.json) | Top | L-GATr-slim | 2,030,626 | 94.177% | 0.986817 | 0.145382 | 0.144473 | 537.01 | 2148.02 |
| [M2v2](../results/t1_m2_c2_top_muon_s42.json) | Top | Coupled GLU + hard pair floor | 2,327,284 | 94.197% | 0.986742 | 0.146988 | 0.145119 | 487.71 | 1999.15 |
| [C2](../results/t1_c2_top_pfn_s42.json) | Top | Local PFN | 57,130 | 91.698% | 0.971725 | 0.204104 | 0.204073 | 94.80 | 302.72 |
| [C1a](../results/t1_c1a_top_shuffled_s42.json) | Top | Shuffled training labels | 2,327,284 | 54.350% | 0.574311 | 0.692786 | 0.687486 | 2.48 | 4.54 |
| [C1b](../results/t1_c1b_top_featshuffle_s42.json) | Top | Permuted M2v2 inputs | 2,327,284 | 49.889% | 0.498575 | 3.192615 | 2.727663 | 1.99 | 3.32 |
| [M4a](../results/t1_m4a_qg_exp_muon_reg_s42.json) | QG | QG with particle ID | 2,327,860 | 84.301% | 0.914528 | 0.370976 | 0.370205 | 41.88 | 105.15 |

Open each report for the exact method, source links, full and filtered test scores, single-model intervals, training history and examples.

[M2v3](experiments/t1_m2_c3_top_muon_reg_s42/experiment.md) · [B2](experiments/t1_b2_c2_matched_muon_reg_s42/experiment.md) · [B1](experiments/t1_b1_top_muon_reg_s42/experiment.md) · [M2v2](experiments/t1_m2_c2_top_muon_s42/experiment.md) · [C2](experiments/t1_c2_top_pfn_s42/experiment.md) · [C1a](experiments/t1_c1a_top_shuffled_s42/experiment.md) · [C1b](experiments/t1_c1b_top_featshuffle_s42/experiment.md) · [M4a](experiments/t1_m4a_qg_exp_muon_reg_s42/experiment.md)

## Observed differences with pointwise 95% intervals

| M2v3 minus | Sample | Accuracy | AUC | NLL | NLL(T) | R50 | R30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B2 | full | +0.001267 [+0.000869, +0.001661] | +0.000578 [+0.000506, +0.000648] | -0.003089 [-0.003481, -0.002686] | -0.003083 [-0.003430, -0.002721] | +42.27 [+0.00, +84.35] | +53.36 [-335.91, +506.96] |
| B2 | filtered | +0.001242 [+0.000847, +0.001610] | +0.000569 [+0.000495, +0.000640] | -0.003050 [-0.003439, -0.002643] | -0.003048 [-0.003388, -0.002686] | +41.50 [+2.62, +83.75] | +83.38 [-315.84, +556.64] |
| B1 | full | +0.001181 [+0.000794, +0.001599] | +0.000481 [+0.000409, +0.000553] | -0.002523 [-0.002927, -0.002137] | -0.002587 [-0.002941, -0.002238] | +36.61 [-10.47, +81.40] | +199.82 [-165.47, +665.65] |
| B1 | filtered | +0.001179 [+0.000811, +0.001562] | +0.000476 [+0.000405, +0.000548] | -0.002507 [-0.002913, -0.002123] | -0.002573 [-0.002931, -0.002231] | +35.74 [-5.99, +80.00] | +210.12 [-186.35, +713.23] |
| M2v2 | full | +0.000985 [+0.000597, +0.001384] | +0.000556 [+0.000476, +0.000636] | -0.004129 [-0.004612, -0.003664] | -0.003233 [-0.003640, -0.002826] | +85.90 [+40.28, +129.32] | +348.69 [-32.23, +823.72] |
| M2v2 | filtered | +0.001010 [+0.000610, +0.001401] | +0.000575 [+0.000501, +0.000658] | -0.004245 [-0.004731, -0.003798] | -0.003335 [-0.003750, -0.002950] | +88.32 [+44.25, +129.66] | +406.33 [+37.36, +893.12] |

Accuracy differences are proportions. Lower NLL and higher values for the other discrimination metrics favor M2v3. The [post hoc protocol](reviews/independent-protocol.md) specifies 2,000 paired class-stratified replicates, RNG seed 42. Resampling one common set of row indices for each pair preserves score dependence. Training and validation calibration are held fixed. The intervals are conditional, unadjusted for multiplicity or test reuse, and assume independent rows within class. The full sample violates exact input uniqueness. No p-values or seed-level effects follow from these intervals.

For example, the observed M2v3–B2 AUC difference is 0.98729771 − 0.98671977 = 0.00057793. For each paired draw we recomputed both AUCs and subtracted. The empirical 2.5% and 97.5% quantiles are 0.00050591 and 0.00064838. Zero lies outside this interval. That addresses finite test samples at fixed weights. A training-seed test would require independent fits.

At the full M2v3 R50 and R30 operating points, about 352 and 86 of 201,914 background jets survive. For instance, 201,914 / 352 = 573.62 at 50% signal efficiency. R30 is sensitive to very few events. In the original 2,000 draws both full-sample rejection intervals against B2 include zero. The filtered R50 interval excludes zero. See the [new simulation](reviews/precision.md) for the numerical uncertainty of those endpoints. Against M2v2 the R50 difference is positive in both analyses, but changes to floors, dropout, decay and horizon occurred together. Its R30 interval excludes zero only after filtering.

## Source and split checks

| Task | Split | Class 0 | Class 1 | Over cap | Repeat rows | In train | In val | Retained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top | train | 605,523 | 605,477 | 134 | 7,363 | — | — | 1,203,637 |
| Top | val | 201,503 | 201,497 | 43 | 814 | 4,692 | — | 397,494 |
| Top | test | 201,914 | 202,086 | 48 | 795 | 4,727 | 1,569 | 396,909 |
| QG | train | 800,000 | 800,000 | 58 | 0 | — | — | 1,600,000 |
| QG | val | 100,000 | 100,000 | 9 | 0 | 0 | — | 200,000 |
| QG | test | 100,000 | 100,000 | 7 | 0 | 0 | 0 | 200,000 |

Repeat rows count later copies within one split. Cross-split counts include every affected row of the later split. Those categories overlap. Retained means first copy with no match to an earlier split. No training examples were actually removed from past fits. Train-only exclusion left 399,273 Top test jets and gave M2v3 AUC 0.987300. Full filtering leaves 396,909 and gives 0.987294. No QG input repetitions were detected under these match rules. Event relatedness and shared simulation systematics remain possible.

Among the 396,909 remaining Top test jets, 5,597 more signal jets share their exact stored generator-level top four-momentum with an earlier row. The first occurrence was in training for 3,721, validation for 1,277 and test for 599. There are also 4,420 additional validation matches. The stricter filter leaves 391,312 test jets. The leading one and three particles gave the same groups as complete inputs. Shared truth momentum suggests possible dependence. It cannot identify an event with certainty. The networks never received these truth fields. Removing only signal jets also changes class balance. M2v3 keeps lower raw loss and higher AUC than B1 and B2 under every policy. [Additional exclusions](reviews/top-source-overlap.md)

M2v3 minus B2 log loss was -0.0030892 nats per jet overall and -0.0030596 after removing 4,727 training matches and restoring the original class proportions. This small change measures the direct contribution of these test rows. It cannot estimate a retraining effect. Separately, among 372 validation inputs shared with training, the assigned-label slope at the fixed endpoint was -0.002328 percentage points on 69 consumed matches versus +0.000750 on 303 unused ones. Omitting one fit at a time gives -0.003714 to +0.000069 for consumed matches. These results do not establish memorization or rule out leakage. [Repeated-input comparisons](reviews/overlap-loss.md)

## Negative controls

**C1a failed** the registered 0.49–0.51 AUC band with 0.574311 [0.572659, 0.576131]. The training-label permutation had correlation -0.000528 with the original labels. Clean validation-prefix AUC moved from 0.373171 to 0.574382, and the higher value selected the checkpoint. Raw top probabilities spanned 0.49317–0.50905. NLL was 0.692786 versus 0.693147 for a constant half-probability. **C1b passed** with 0.498575 [0.496731, 0.500152]. Neither control can certify absence of leakage.

C1a Brier score 0.249819 is close to the constant predictor’s 0.250000. Its filtered AUC is 0.574308. These observations are compatible with small but structured residuals. The source-aligned C1b train-exclusion AUC is 0.498660. Its log odds correlate 0.9999999999 with permuted M2v2. C1b’s corrected dCor is 0.838147 in a mixed target-zero group. Physical mass claims for this group are invalid.

## Calibration, backgrounds and symmetry

| Run | Brier ↓ | T | ECE ↓ | ECE(T) ↓ | dCor ± SE ↓ | JSD ↓ | Window R50 ↑ | Window R30 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2v3 | 0.04218 | 1.12683 | 0.00759 | 0.00143 | 0.6644 ± 0.0025 | 0.6397 | 108.52 | 474.54 |
| B2 | 0.04311 | 1.12464 | 0.00743 | 0.00139 | 0.6757 ± 0.0026 | 0.6498 | 104.86 | 399.97 |
| B1 | 0.04298 | 1.12028 | 0.00707 | 0.00117 | 0.6723 ± 0.0025 | 0.6424 | 106.05 | 417.88 |
| M2v2 | 0.04299 | 1.17931 | 0.00775 | 0.00255 | 0.6692 ± 0.0026 | 0.6383 | 95.56 | 399.97 |
| C2 | 0.06136 | 1.02902 | 0.00146 | 0.00134 | 0.7975 ± 0.0018 | 0.6529 | 17.79 | 54.26 |
| C1a | 0.24982 | 0.03259 | 0.04218 | 0.00484 | 0.0757 ± 0.0025 | 0.0016 | 2.56 | 4.87 |
| C1b | 0.46417 | 1.17931 | 0.45064 | 0.44092 | — | — | — | — |
| M4a | 0.11469 | 1.07839 | 0.01199 | 0.00310 | 0.2052 ± 0.0035 | 0.3088 | 30.22 | 89.47 |

Mass windows in GeV are [140.0, 210.0] for Top and [25, 55] for QG. dCor uses a random negative-class subsample. Its errors reflect a block jackknife only. Jensen–Shannon divergence compares selected to inclusive negative-class histograms within the specified mass ranges. Temperature scaling preserves the mathematical ranking. ECE depends on binning. See the [clipping checks and exact histogram counts](reviews/score-conventions.md).

At γ = 5, M2v3 with jointly transformed reference vectors has mean and maximum relative logit errors 0.00169399 and 0.0746095. The mean and maximum probability changes are 0.000149693 and 0.0118494. Holding reference vectors fixed gives mean probability change 0.137474. Only the former addresses the joint symmetry. These are aggregate measurements from the [original record](../results/t1_m2_c3_top_muon_reg_s42.json). Its probe and boost prefixes contain 161 of 10,000 and 6 of 1,024 rows excluded by the stricter filter respectively. They are descriptive and share inputs with the original analysis.

## Verification coverage

The maximum absolute discrepancy across independently recomputed full validation and test metrics was 4.55e-13. The largest archived single-model bootstrap discrepancy was 3.42e-10. The maximum discrepancy in paired summaries was 4.55e-13. The [score replay](../scripts/audit_scores.py) checked 64 saved example records against labels, scores and multiplicities. An audit-time digest does not reconstruct missing event IDs or prove how a model was trained. See the [evidence guide](../results/README.md) for missing original data.

[Historical pre-audit summary](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05009f576a76329119a3a9cc2b0f3570338/reports/summary.md) · [Paper](paper.pdf) · [Public results](https://burnycoder.github.io/collider-physics-machine-learning/)


## Independent CPU sample

On fixed validation examples, 41 of 64 model–jet pairs exceeded the raw score tolerance on CPU. Predicted classes changed in 0 pairs. The same jets recur across models. This small check cannot estimate the mismatch rate. [Independent review and sample](reviews/independent-2026-12-29.md)

**Full-length ablations.** The [first A3-Reg trace](../results/_partial_top.json) ends at training step 15,000. Its last logged validation was at step 10,000. The separate attempt [`t1_a3_reg_followup_s42`](../results/_partial_top_followup.json) ends at training step 3,400 with no logged validation. A1-Reg has a [protocol](reviews/full-ablation-plan.md) but no archived fit. No frozen test result exists for either ablation. The early factorial study is separate.

[Every Top pair, including training time and calibration](reviews/direct-comparisons.md)

## Verification from the released models

Replayed **8 of 8** archived evaluations from pinned parameters. Of 6,049,000 validation and test predictions, 6,049,000 matched both logits exactly and 0 changed the predicted class. Maximum absolute change in class-one probability 0. These counts include the same jets across runs. On M2v3, 0/1,024 jets changed decisions under at least one joint FP32 boost, versus 166/1,024 with fixed lab references. On M4a, 0/1,024 jets changed decisions under at least one joint FP32 boost, versus 198/1,024 with fixed lab references. M2v2 changed class on 3 distinct jets under joint FP32 boosts. The largest absolute probability change under a joint FP32 boost was 0.176 (M2v2). For the same model the FP64 maximum was 7.902e-08. Stable accuracy can hide both probability drift and offsetting class changes. Numerical agreement on a fixed prefix cannot establish exact symmetry. [Release check](reviews/released-weights.md) · [Follow-up protocol](reviews/validation-control-protocol.md)

## Follow-up with shuffled training labels

Validation-only controls have 9 of 9 fits frozen and 9 assessments complete. At training seed 42, 5/5 final AUCs on B fell outside [0.49, 0.51] (range 0.4212 to 0.6489). At permutation seed 1337, 5/5 final AUCs on B fell outside [0.49, 0.51] (range 0.3166 to 0.5810). A selected the earlier state in 6/9 fits. Among these, selection raised B AUC in 6, lowered it in 0 and left it unchanged in 0. Out-of-band ranking recurred with a different shuffled target assignment and the same initialization and input order. The two groups share the first fit. The original C1a failure stands.

On the first optimizer batch, only the shuffled labels matched both logged loss and gradient norm within tolerance in 9/9 fits. Both assignments matched in 0, and the shuffled targets missed at least one tolerance in 0. Replaying the released states on A and B reproduced both logits exactly for 1,728,000 of 1,728,000 predictions with 0 class changes. Jets recur across states. This check cannot certify the targets of every update or the historical fit.

Of 9 fixed endpoints, 5 fell below the AUC band and 4 above it. Relative to predicting one half, log loss changed by -0.000280 to +0.000324 nats per jet. Log-odds SD ranged from 0.000282 to 0.002528. Excluding overlaps and repeats from A switched 0/9 checkpoint decisions. Ranks measure ordering even for almost constant probabilities. Neither an AUC difference nor a rank correlation establishes a causal mechanism or proves leakage absent.

[Protocol, scores and uncertainty](reviews/validation-controls.md)

On validation panel B, for 9 of 9 final shuffled-training-label controls, reassigning evaluation labels within mass and particle-count bins gave an average AUC closer to the observed AUC than the unrestricted mean of 0.5. Observed minus expected AUC ranged from -0.010088 to +0.023323. Our original label control C1a still scored 0.573954 against a joint-bin mean of 0.544775 on B. The remaining gap has no unique explanation. This post hoc check cannot rule out leakage. [Restricted permutations](reviews/control-ranking.md)

## Input checks

On filtered Top jets, proximity to the reference top mass alone gives AUC 0.9273. Comparing signal and background within the same 10 GeV mass and five-particle count bins gives 0.9314 for M2v3 and 0.9280 for B2. The paired difference is 0.003389 [0.002743, 0.004036] (approximate conditional 95% interval). The required class support leaves 57,280/198,384 background and 193,283/198,525 signal jets. This post hoc comparison changes the population and leaves finer variation within bins. It cannot isolate a mechanism. [Methods and all strata](reviews/input-sensitivity.md)

## Bootstrap precision

With 100,000 paired draws per panel, the M2v3 minus B2 R50 interval is [+3.01, +84.67] on the full sample and [+1.47, +84.06] after filtering. In independent batches of 2,000 draws, the respective lower bounds were positive in 47/50 and 39/50 batches. This measures simulation variability on fixed scores. It cannot resolve uncertainty from the original split, training or adaptive selection. [All endpoints and replication assumptions](reviews/precision.md)

## Probe definitions

On 2,000 Top and 2,000 QG test jets, the rank correlations between local and [FastJet (Cacciari et al.)](https://arxiv.org/abs/1111.6097) versions of [Thaler & Van Tilburg’s τ₃/τ₂](https://arxiv.org/abs/1011.2268) were 0.8796 and 0.5751. These observables are sensitive to the definition. Fixed-penalty and control readouts are available for 6 of 6 original taggers with probes.

After excluding repeated jets and matches to earlier splits, a standard [ridge regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) on M2v3 features gave test R² 0.9785 for mass versus 0.9748 from B2 (9,839 jets). For τ₃/τ₂ (1,987 jets), R² was 0.5897 versus 0.6107 using local axes and 0.6152 versus 0.6460 using exclusive kₜ axes from [Cacciari et al.’s FastJet](https://arxiv.org/abs/1111.6097). For M2v3 on this last target, permuting validation targets gave -0.0347 and predicting their mean gave -0.0007. Negative R² means greater squared error than predicting the test mean. The two definitions have different target variances. Recovering a property from features cannot establish that it drives classification.

For M2v3, mass R² was 0.9785 versus 0.0245 after shuffling the validation targets. Of 2,000 further shuffles, 601 gave positive test R² and 88 reached or exceeded that first shuffled value. For B2, mass R² was 0.9748 versus 0.0249 after shuffling the validation targets. Of 2,000 further shuffles, 585 gave positive test R² and 76 reached or exceeded that first shuffled value. These counts describe the effect of reassigning validation targets. They cannot establish that the classification experiment is free of leakage. [Targets and controls](reviews/probe-sensitivity.md)

## Fixed-weight interventions

Validation-only interventions cover 4 of 4 eligible classifiers. M2v3 used 397,494 retained validation jets. Turning off each addition separately changed raw log loss by Pair +0.684683, S→V +0.000666, V→S +0.861490 nats per jet. Positive changes mean worse predictions. Removing all three changed 203,780 class decisions. At the same zero logit-difference cut the edited network predicted class one on 0 of 397,494 jets, with AUC 0.900184. Pair is the additive attention bias. S→V and V→S are the extra scalar-to-vector and vector-to-scalar projections. These changes test reliance by fitted networks. Training with the component absent could give different results. [All validation contrasts](reviews/ablations.md)

## QG follow-up

On 200,000 Pythia jets, raw log loss was 0.370976 for M4a and 0.370019 for the fresh same-width slim model. M4a minus slim was +0.000957 [+0.000538, +0.001411] nats per jet. The lower observed loss for slim contradicts the directional prediction. Both endpoints favor slim. Applying the same M4a weights to 200,000 Herwig jets changed raw loss by +0.239453 [+0.234955, +0.243910] nats relative to Pythia. The lower observed loss for Pythia agrees with the directional prediction. Both endpoints favor Pythia. On Herwig, M4a minus slim was +0.006863 [+0.006260, +0.007466] nats. The change in this gap was +0.005906 [+0.005161, +0.006631] nats. Brackets show pointwise 95% resampling intervals for fixed classifiers. They quantify finite-sample variation within the simulations. They omit training variability and uncertainty about the simulators’ agreement with real jets. [Design, data and contrasts](reviews/qg-comparison.md)

## Early Top training in matched seed blocks

**Early Top training.** 32/32 fits at 2,500 updates, 8 complete seed blocks. The design varies two components during training. The endpoint is validation loss in nats per jet. Lower is better. Our coupling (−0.002928 mean, 7/8 negative among non-ties, Holm p = 0.1406) — direction unresolved. Our pair bias (+0.001666 mean, 1/8 negative among non-ties, Holm p = 0.1406) — direction unresolved, and the mean contradicts the predicted reduction. Interaction (−0.004325 mean, 8/8 negative among non-ties, Holm p = 0.02344) — negative interaction. No mean changes sign on the stricter panel. This does not establish equivalence. The sign tests address consistency across seeds on fixed data. These short fits cannot establish a gain after full training or settle the original hypotheses. Replaying 32 released Top fits reproduced both logits exactly for 1,024,000 of 1,024,000 predictions on the same 32,000 validation jets. 0 decisions changed. [All cells, protocol and limitations](reviews/early-factorial.md)
