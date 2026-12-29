# Experiment index

**Original study** · **8 test evaluations** (7 Top, 1 QG), **7 released checkpoints**, and **2 paused fits**. C1b reuses a model. The observed benchmark training seed is 42. No registered multi-seed test is complete. The original queue is paused.

**Full-length ablations.** The [first A3-Reg trace](../../results/_partial_top.json) ends at training step 15,000. Its last logged validation was at step 10,000. The separate attempt [`t1_a3_reg_followup_s42`](../../results/_partial_top_followup.json) ends at training step 3,400 with no logged validation. A1-Reg has a [protocol](../reviews/full-ablation-plan.md) but no archived fit. No frozen test result exists for either ablation. The early factorial study is separate.

Each test row has a selected checkpoint or an explicitly reused one. Inputs, objective, optimizer, budgets and status are in the [run matrix](../runs.md). The measured classifiers used supervised cross-entropy without a curriculum. The auxiliary regressions use penalized squared error. The [metric guide](../standardized-methods-review.md) explains what each score measures.

| Run | Task | Method | Params | Accuracy ↑ | AUC ↑ | NLL ↓ | NLL(T) ↓ | R50 ↑ | R30 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [M2v3](../../results/t1_m2_c3_top_muon_reg_s42.json) | Top | Coupled GLU + smooth pair bias | 2,327,284 | 94.295% | 0.987298 | 0.142859 | 0.141886 | 573.62 | 2347.84 |
| [B2](../../results/t1_b2_c2_matched_muon_reg_s42.json) | Top | Wider L-GATr-slim | 2,339,042 | 94.168% | 0.986720 | 0.145948 | 0.144969 | 531.35 | 2294.48 |
| [B1](../../results/t1_b1_top_muon_reg_s42.json) | Top | L-GATr-slim | 2,030,626 | 94.177% | 0.986817 | 0.145382 | 0.144473 | 537.01 | 2148.02 |
| [M2v2](../../results/t1_m2_c2_top_muon_s42.json) | Top | Coupled GLU + hard pair floor | 2,327,284 | 94.197% | 0.986742 | 0.146988 | 0.145119 | 487.71 | 1999.15 |
| [C2](../../results/t1_c2_top_pfn_s42.json) | Top | Local PFN | 57,130 | 91.698% | 0.971725 | 0.204104 | 0.204073 | 94.80 | 302.72 |
| [C1a](../../results/t1_c1a_top_shuffled_s42.json) | Top | Shuffled training labels | 2,327,284 | 54.350% | 0.574311 | 0.692786 | 0.687486 | 2.48 | 4.54 |
| [C1b](../../results/t1_c1b_top_featshuffle_s42.json) | Top | Permuted M2v2 inputs | 2,327,284 | 49.889% | 0.498575 | 3.192615 | 2.727663 | 1.99 | 3.32 |
| [M4a](../../results/t1_m4a_qg_exp_muon_reg_s42.json) | QG | QG with particle ID | 2,327,860 | 84.301% | 0.914528 | 0.370976 | 0.370205 | 41.88 | 105.15 |

[M2v3](t1_m2_c3_top_muon_reg_s42/experiment.md) · [B2](t1_b2_c2_matched_muon_reg_s42/experiment.md) · [B1](t1_b1_top_muon_reg_s42/experiment.md) · [M2v2](t1_m2_c2_top_muon_s42/experiment.md) · [C2](t1_c2_top_pfn_s42/experiment.md) · [C1a](t1_c1a_top_shuffled_s42/experiment.md) · [C1b](t1_c1b_top_featshuffle_s42/experiment.md) · [M4a](t1_m4a_qg_exp_muon_reg_s42/experiment.md)

[Stage 1 validation screens and M1](t1_stage1_screening/experiment.md) · [Learnings](learnings.md) · [Signed differences](../summary.md)

## [M2v2 · Coupled GLU + hard pair floor](t1_m2_c2_top_muon_s42/experiment.md)

Train the joint-normalization and global-token variant chosen from short validation screens, using hard floors on pair features. The final logged validation loss was higher than earlier values. The stored best checkpoint precedes the last saved state. Interpreting this as proof of memorization, or attributing later gains solely to a pair-feature floor, would require new controls.

## [C1b · Permuted M2v2 inputs](t1_c1b_top_featshuffle_s42/experiment.md)

Break the correspondence between whole jets and test labels while preserving each jet internally. Validation remains unpermuted. Passed the AUC band but made confident mistakes and had much higher log loss. The original mass and train-exclusion fields used the wrong input order. The corrected statistics are permutation diagnostics only.

## [C1a · Shuffled training labels](t1_c1a_top_shuffled_s42/experiment.md)

Permute the training targets while keeping validation and test labels intact. Chance associations can remain. Failed the registered AUC band. Tiny variation in nearly constant probabilities can carry ranking information. Validation-based selection can favor a positive sign. The data do not identify a unique cause or establish freedom from leakage.

## [C2 · Local PFN](t1_c2_top_pfn_s42/experiment.md)

Provide a fast set-based comparison using a per-particle network, masked sum and jet-level network on detector features. This local implementation had lower test accuracy and AUC and higher log loss than B1 and B2. Architecture size, data representation, optimizer and update budget all differ. This is neither a lower bound nor an exact reproduction of the published PFN.

## [M2v3 · Coupled GLU + smooth pair bias](t1_m2_c3_top_muon_reg_s42/experiment.md)

Compare a joint vector–scalar GLU and smooth rest-frame pair bias with two regularized slim baselines. The selected checkpoint has lower raw NLL and higher AUC than B1 and B2. In the original paired analysis the full-sample intervals for both rejection measures against either control include zero. With more draws the R50 bounds against B2 are positive on both panels. R30 and both rejection comparisons with B1 remain inconclusive. Combined changes, a mid-pass reshuffle absent from both baselines, post hoc selection and one seed limit attribution.

## [B1 · L-GATr-slim](t1_b1_top_muon_reg_s42/experiment.md)

Test the upstream slim backbone under the same local optimizer and regularization recipe as M2v3. This is a recipe-matched baseline. It had fewer parameters and less elapsed training time. Its architecture and preprocessing differ from a reproduction of the published paper's complete pipeline.

## [B2 · Wider L-GATr-slim](t1_b2_c2_matched_muon_reg_s42/experiment.md)

Increase hidden scalar width to approximate the total parameter count of the coupled model. Keep the optimizer recipe, training horizon and input features fixed. Additional width did not match the observed AUC of M2v3 here. Similar parameter count leaves representation, optimization geometry, throughput and tuning effort unmatched. This does not exclude capacity as a general explanation.

## [M4a · QG with particle ID](t1_m4a_qg_exp_muon_reg_s42/experiment.md)

Apply the M2v3 recipe to a distinct classification task by training new weights with particle identities and charge. The model separates simulated light quark and gluon jets on the local file split. B5a stopped before its final test evaluation. Cross-paper differences and a separate training run do not measure transfer or an architectural gain.

## [M1 · paused](t1_m1_top_s42/experiment.md)

Latest checkpoint 50,000, last log step 50,200, best logged validation AUC 0.982454 at step 50,000. No frozen test result. Progress after the latest saved checkpoint is not resumable from the logs.

## [B5a · paused](t1_b5a_qg_exp_muon_reg_s42/experiment.md)

Latest checkpoint 40,000, last log step 42,600, best logged validation AUC 0.910177 at step 35,000. No frozen test result. Progress after the latest saved checkpoint is not resumable from the logs.

## Follow-up with shuffled training labels

Validation-only controls have 9 of 9 fits frozen and 9 assessments complete. At training seed 42, 5/5 final AUCs on B fell outside [0.49, 0.51] (range 0.4212 to 0.6489). At permutation seed 1337, 5/5 final AUCs on B fell outside [0.49, 0.51] (range 0.3166 to 0.5810). A selected the earlier state in 6/9 fits. Among these, selection raised B AUC in 6, lowered it in 0 and left it unchanged in 0. Out-of-band ranking recurred with a different shuffled target assignment and the same initialization and input order. The two groups share the first fit. The original C1a failure stands.

On the first optimizer batch, only the shuffled labels matched both logged loss and gradient norm within tolerance in 9/9 fits. Both assignments matched in 0, and the shuffled targets missed at least one tolerance in 0. Replaying the released states on A and B reproduced both logits exactly for 1,728,000 of 1,728,000 predictions with 0 class changes. Jets recur across states. This check cannot certify the targets of every update or the historical fit.

| Cell | Training seed | Permutation seed | Status | A choice | Fit s | Assessment s | Final B AUC [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1](../experiments/validation_c1a_s42_p1337/experiment.md) | 42 | 1337 | Assessed | 2000 | 534.0 | 76.8 | 0.432102 [0.425744, 0.438387] |
| [2](../experiments/validation_c1a_s42_p1338/experiment.md) | 42 | 1338 | Assessed | 2000 | 531.8 | 76.7 | 0.648589 [0.643193, 0.654495] |
| [3](../experiments/validation_c1a_s42_p1339/experiment.md) | 42 | 1339 | Assessed | 2000 | 526.7 | 85.4 | 0.648858 [0.642870, 0.654951] |
| [4](../experiments/validation_c1a_s42_p1340/experiment.md) | 42 | 1340 | Assessed | 1000 | 525.9 | 85.6 | 0.612589 [0.606109, 0.619088] |
| [5](../experiments/validation_c1a_s42_p1341/experiment.md) | 42 | 1341 | Assessed | 1000 | 544.5 | 90.1 | 0.421187 [0.414973, 0.427285] |
| [6](../experiments/validation_c1a_s0_p1337/experiment.md) | 0 | 1337 | Assessed | 1000 | 519.4 | 76.5 | 0.353346 [0.347300, 0.359528] |
| [7](../experiments/validation_c1a_s1_p1337/experiment.md) | 1 | 1337 | Assessed | 1000 | 515.0 | 76.8 | 0.581017 [0.574480, 0.587124] |
| [8](../experiments/validation_c1a_s2_p1337/experiment.md) | 2 | 1337 | Assessed | 1000 | 515.1 | 76.9 | 0.316607 [0.310785, 0.322543] |
| [9](../experiments/validation_c1a_s3_p1337/experiment.md) | 3 | 1337 | Assessed | 1000 | 513.3 | 77.1 | 0.407009 [0.400872, 0.412908] |

[Design, evidence and interpretation](../reviews/validation-controls.md)

## Shuffling evaluation labels within bins

On validation panel B, for 9 of 9 final shuffled-training-label controls, reassigning evaluation labels within mass and particle-count bins gave an average AUC closer to the observed AUC than the unrestricted mean of 0.5. Observed minus expected AUC ranged from -0.010088 to +0.023323. Our original label control C1a still scored 0.573954 against a joint-bin mean of 0.544775 on B. The remaining gap has no unique explanation. This post hoc check cannot rule out leakage. [Pooled AUC analysis](../reviews/control-ranking.md)

## Auxiliary readouts

On 2,000 Top and 2,000 QG test jets, the rank correlations between local and [FastJet (Cacciari et al.)](https://arxiv.org/abs/1111.6097) versions of [Thaler & Van Tilburg’s τ₃/τ₂](https://arxiv.org/abs/1011.2268) were 0.8796 and 0.5751. These observables are sensitive to the definition. Fixed-penalty and control readouts are available for 6 of 6 original taggers with probes.

After excluding repeated jets and matches to earlier splits, a standard [ridge regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) on M2v3 features gave test R² 0.9785 for mass versus 0.9748 from B2 (9,839 jets). For τ₃/τ₂ (1,987 jets), R² was 0.5897 versus 0.6107 using local axes and 0.6152 versus 0.6460 using exclusive kₜ axes from [Cacciari et al.’s FastJet](https://arxiv.org/abs/1111.6097). For M2v3 on this last target, permuting validation targets gave -0.0347 and predicting their mean gave -0.0007. Negative R² means greater squared error than predicting the test mean. The two definitions have different target variances. Recovering a property from features cannot establish that it drives classification.

For M2v3, mass R² was 0.9785 versus 0.0245 after shuffling the validation targets. Of 2,000 further shuffles, 601 gave positive test R² and 88 reached or exceeded that first shuffled value. For B2, mass R² was 0.9748 versus 0.0249 after shuffling the validation targets. Of 2,000 further shuffles, 585 gave positive test R² and 76 reached or exceeded that first shuffled value. These counts describe the effect of reassigning validation targets. They cannot establish that the classification experiment is free of leakage. [All measurements and limitations](../reviews/probe-sensitivity.md)

## Fixed-weight interventions

Validation-only interventions cover 4 of 4 eligible classifiers. M2v3 used 397,494 retained validation jets. Turning off each addition separately changed raw log loss by Pair +0.684683, S→V +0.000666, V→S +0.861490 nats per jet. Positive changes mean worse predictions. Removing all three changed 203,780 class decisions. At the same zero logit-difference cut the edited network predicted class one on 0 of 397,494 jets, with AUC 0.900184. Pair is the additive attention bias. S→V and V→S are the extra scalar-to-vector and vector-to-scalar projections. These changes test reliance by fitted networks. Training with the component absent could give different results. [Method and results](../reviews/ablations.md)

## Same-width QG baseline and external evaluation

On 200,000 Pythia jets, raw log loss was 0.370976 for M4a and 0.370019 for the fresh same-width slim model. M4a minus slim was +0.000957 [+0.000538, +0.001411] nats per jet. The lower observed loss for slim contradicts the directional prediction. Both endpoints favor slim. Applying the same M4a weights to 200,000 Herwig jets changed raw loss by +0.239453 [+0.234955, +0.243910] nats relative to Pythia. The lower observed loss for Pythia agrees with the directional prediction. Both endpoints favor Pythia. On Herwig, M4a minus slim was +0.006863 [+0.006260, +0.007466] nats. The change in this gap was +0.005906 [+0.005161, +0.006631] nats. Brackets show pointwise 95% resampling intervals for fixed classifiers. They quantify finite-sample variation within the simulations. They omit training variability and uncertainty about the simulators’ agreement with real jets. [Design, data and contrasts](../reviews/qg-comparison.md)

[Experiment](qg_slim_followup_s42/experiment.md) · [Learnings](qg_slim_followup_s42/learnings.md)

## Early Top training in matched seed blocks

**Early Top training.** 32/32 fits at 2,500 updates, 8 complete seed blocks. The design varies two components during training. The endpoint is validation loss in nats per jet. Lower is better. Our coupling (−0.002928 mean, 7/8 negative among non-ties, Holm p = 0.1406) — direction unresolved. Our pair bias (+0.001666 mean, 1/8 negative among non-ties, Holm p = 0.1406) — direction unresolved, and the mean contradicts the predicted reduction. Interaction (−0.004325 mean, 8/8 negative among non-ties, Holm p = 0.02344) — negative interaction. No mean changes sign on the stricter panel. This does not establish equivalence. The sign tests address consistency across seeds on fixed data. These short fits cannot establish a gain after full training or settle the original hypotheses. Replaying 32 released Top fits reproduced both logits exactly for 1,024,000 of 1,024,000 predictions on the same 32,000 validation jets. 0 decisions changed. [All cells, protocol and limitations](../reviews/early-factorial.md)

| Cell | Seed | CP | Enabled | Raw NLL | Accuracy | AUC | R50 | R30 | Source |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1491883002 | 11 | Both | [0.175161](../experiments/top_early_1491883002_11/experiment.md) | 0.927687 | 0.980491 | 205.92 | 745.24 | [Record](../../results/early_top/cell-01.json) · [Logits](../../results/early_top/cell-01.npz) |
| 2 | 1491883002 | 00 | Neither | [0.175074](../experiments/top_early_1491883002_00/experiment.md) | 0.928000 | 0.980504 | 190.85 | 680.43 | [Record](../../results/early_top/cell-02.json) · [Logits](../../results/early_top/cell-02.npz) |
| 3 | 1491883002 | 10 | Coupling only | [0.176587](../experiments/top_early_1491883002_10/experiment.md) | 0.928344 | 0.979933 | 188.55 | 521.67 | [Record](../../results/early_top/cell-03.json) · [Logits](../../results/early_top/cell-03.npz) |
| 4 | 1491883002 | 01 | Pair bias only | [0.177830](../experiments/top_early_1491883002_01/experiment.md) | 0.927906 | 0.979657 | 159.69 | 504.84 | [Record](../../results/early_top/cell-04.json) · [Logits](../../results/early_top/cell-04.npz) |
| 5 | 1592698377 | 00 | Neither | [0.181666](../experiments/top_early_1592698377_00/experiment.md) | 0.927719 | 0.980846 | 200.64 | 680.43 | [Record](../../results/early_top/cell-05.json) · [Logits](../../results/early_top/cell-05.npz) |
| 6 | 1592698377 | 10 | Coupling only | [0.179425](../experiments/top_early_1592698377_10/experiment.md) | 0.928250 | 0.980689 | 217.36 | 601.92 | [Record](../../results/early_top/cell-06.json) · [Logits](../../results/early_top/cell-06.npz) |
| 7 | 1592698377 | 01 | Pair bias only | [0.179012](../experiments/top_early_1592698377_01/experiment.md) | 0.927813 | 0.980586 | 211.49 | 680.43 | [Record](../../results/early_top/cell-07.json) · [Logits](../../results/early_top/cell-07.npz) |
| 8 | 1592698377 | 11 | Both | [0.173259](../experiments/top_early_1592698377_11/experiment.md) | 0.931844 | 0.981270 | 217.36 | 601.92 | [Record](../../results/early_top/cell-08.json) · [Logits](../../results/early_top/cell-08.npz) |
| 9 | 15324323 | 10 | Coupling only | [0.186511](../experiments/top_early_15324323_10/experiment.md) | 0.927375 | 0.979151 | 170.11 | 447.14 | [Record](../../results/early_top/cell-09.json) · [Logits](../../results/early_top/cell-09.npz) |
| 10 | 15324323 | 01 | Pair bias only | [0.188807](../experiments/top_early_15324323_01/experiment.md) | 0.924844 | 0.977225 | 142.27 | 411.84 | [Record](../../results/early_top/cell-10.json) · [Logits](../../results/early_top/cell-10.npz) |
| 11 | 15324323 | 11 | Both | [0.185734](../experiments/top_early_15324323_11/experiment.md) | 0.926094 | 0.979075 | 163.02 | 521.67 | [Record](../../results/early_top/cell-11.json) · [Logits](../../results/early_top/cell-11.npz) |
| 12 | 15324323 | 00 | Neither | [0.182774](../experiments/top_early_15324323_00/experiment.md) | 0.927031 | 0.980651 | 226.81 | 745.24 | [Record](../../results/early_top/cell-12.json) · [Logits](../../results/early_top/cell-12.npz) |
| 13 | 2147167773 | 01 | Pair bias only | [0.177749](../experiments/top_early_2147167773_01/experiment.md) | 0.928156 | 0.979746 | 205.92 | 539.66 | [Record](../../results/early_top/cell-13.json) · [Logits](../../results/early_top/cell-13.npz) |
| 14 | 2147167773 | 11 | Both | [0.175214](../experiments/top_early_2147167773_11/experiment.md) | 0.929531 | 0.980529 | 198.10 | 626.00 | [Record](../../results/early_top/cell-14.json) · [Logits](../../results/early_top/cell-14.npz) |
| 15 | 2147167773 | 00 | Neither | [0.173682](../experiments/top_early_2147167773_00/experiment.md) | 0.930219 | 0.980242 | 198.10 | 601.92 | [Record](../../results/early_top/cell-15.json) · [Logits](../../results/early_top/cell-15.npz) |
| 16 | 2147167773 | 10 | Coupling only | [0.172432](../experiments/top_early_2147167773_10/experiment.md) | 0.930656 | 0.981369 | 214.38 | 601.92 | [Record](../../results/early_top/cell-16.json) · [Logits](../../results/early_top/cell-16.npz) |
| 17 | 1403467358 | 11 | Both | [0.176364](../experiments/top_early_1403467358_11/experiment.md) | 0.929312 | 0.981299 | 230.15 | 601.92 | [Record](../../results/early_top/cell-17.json) · [Logits](../../results/early_top/cell-17.npz) |
| 18 | 1403467358 | 00 | Neither | [0.178399](../experiments/top_early_1403467358_00/experiment.md) | 0.927719 | 0.979634 | 211.49 | 652.08 | [Record](../../results/early_top/cell-18.json) · [Logits](../../results/early_top/cell-18.npz) |
| 19 | 1403467358 | 10 | Coupling only | [0.176254](../experiments/top_early_1403467358_10/experiment.md) | 0.928906 | 0.981185 | 223.57 | 601.92 | [Record](../../results/early_top/cell-19.json) · [Logits](../../results/early_top/cell-19.npz) |
| 20 | 1403467358 | 01 | Pair bias only | [0.178686](../experiments/top_early_1403467358_01/experiment.md) | 0.927656 | 0.979990 | 223.57 | 579.63 | [Record](../../results/early_top/cell-20.json) · [Logits](../../results/early_top/cell-20.npz) |
| 21 | 1785332468 | 00 | Neither | [0.174894](../experiments/top_early_1785332468_00/experiment.md) | 0.929500 | 0.980157 | 193.21 | 504.84 | [Record](../../results/early_top/cell-21.json) · [Logits](../../results/early_top/cell-21.npz) |
| 22 | 1785332468 | 10 | Coupling only | [0.175624](../experiments/top_early_1785332468_10/experiment.md) | 0.928969 | 0.980147 | 200.64 | 626.00 | [Record](../../results/early_top/cell-22.json) · [Logits](../../results/early_top/cell-22.npz) |
| 23 | 1785332468 | 01 | Pair bias only | [0.178626](../experiments/top_early_1785332468_01/experiment.md) | 0.927469 | 0.980929 | 200.64 | 680.43 | [Record](../../results/early_top/cell-23.json) · [Logits](../../results/early_top/cell-23.npz) |
| 24 | 1785332468 | 11 | Both | [0.175290](../experiments/top_early_1785332468_11/experiment.md) | 0.929500 | 0.980239 | 184.12 | 680.43 | [Record](../../results/early_top/cell-24.json) · [Logits](../../results/early_top/cell-24.npz) |
| 25 | 1121982622 | 10 | Coupling only | [0.171832](../experiments/top_early_1121982622_10/experiment.md) | 0.930250 | 0.980774 | 217.36 | 558.93 | [Record](../../results/early_top/cell-25.json) · [Logits](../../results/early_top/cell-25.npz) |
| 26 | 1121982622 | 01 | Pair bias only | [0.184685](../experiments/top_early_1121982622_01/experiment.md) | 0.927875 | 0.978212 | 150.48 | 422.97 | [Record](../../results/early_top/cell-26.json) · [Logits](../../results/early_top/cell-26.npz) |
| 27 | 1121982622 | 11 | Both | [0.174464](../experiments/top_early_1121982622_11/experiment.md) | 0.929594 | 0.980220 | 208.67 | 680.43 | [Record](../../results/early_top/cell-27.json) · [Logits](../../results/early_top/cell-27.npz) |
| 28 | 1121982622 | 00 | Neither | [0.175360](../experiments/top_early_1121982622_00/experiment.md) | 0.929094 | 0.980041 | 179.89 | 504.84 | [Record](../../results/early_top/cell-28.json) · [Logits](../../results/early_top/cell-28.npz) |
| 29 | 1285844343 | 01 | Pair bias only | [0.182299](../experiments/top_early_1285844343_01/experiment.md) | 0.926063 | 0.979294 | 193.21 | 579.63 | [Record](../../results/early_top/cell-29.json) · [Logits](../../results/early_top/cell-29.npz) |
| 30 | 1285844343 | 11 | Both | [0.171490](../experiments/top_early_1285844343_11/experiment.md) | 0.931187 | 0.980940 | 205.92 | 626.00 | [Record](../../results/early_top/cell-30.json) · [Logits](../../results/early_top/cell-30.npz) |
| 31 | 1285844343 | 00 | Neither | [0.175220](../experiments/top_early_1285844343_00/experiment.md) | 0.929156 | 0.980706 | 217.36 | 626.00 | [Record](../../results/early_top/cell-31.json) · [Logits](../../results/early_top/cell-31.npz) |
| 32 | 1285844343 | 10 | Coupling only | [0.172281](../experiments/top_early_1285844343_10/experiment.md) | 0.930688 | 0.980817 | 208.67 | 601.92 | [Record](../../results/early_top/cell-32.json) · [Logits](../../results/early_top/cell-32.npz) |

[Cell 1 learnings](top_early_1491883002_11/learnings.md) · [Cell 2 learnings](top_early_1491883002_00/learnings.md) · [Cell 3 learnings](top_early_1491883002_10/learnings.md) · [Cell 4 learnings](top_early_1491883002_01/learnings.md) · [Cell 5 learnings](top_early_1592698377_00/learnings.md) · [Cell 6 learnings](top_early_1592698377_10/learnings.md) · [Cell 7 learnings](top_early_1592698377_01/learnings.md) · [Cell 8 learnings](top_early_1592698377_11/learnings.md) · [Cell 9 learnings](top_early_15324323_10/learnings.md) · [Cell 10 learnings](top_early_15324323_01/learnings.md) · [Cell 11 learnings](top_early_15324323_11/learnings.md) · [Cell 12 learnings](top_early_15324323_00/learnings.md) · [Cell 13 learnings](top_early_2147167773_01/learnings.md) · [Cell 14 learnings](top_early_2147167773_11/learnings.md) · [Cell 15 learnings](top_early_2147167773_00/learnings.md) · [Cell 16 learnings](top_early_2147167773_10/learnings.md) · [Cell 17 learnings](top_early_1403467358_11/learnings.md) · [Cell 18 learnings](top_early_1403467358_00/learnings.md) · [Cell 19 learnings](top_early_1403467358_10/learnings.md) · [Cell 20 learnings](top_early_1403467358_01/learnings.md) · [Cell 21 learnings](top_early_1785332468_00/learnings.md) · [Cell 22 learnings](top_early_1785332468_10/learnings.md) · [Cell 23 learnings](top_early_1785332468_01/learnings.md) · [Cell 24 learnings](top_early_1785332468_11/learnings.md) · [Cell 25 learnings](top_early_1121982622_10/learnings.md) · [Cell 26 learnings](top_early_1121982622_01/learnings.md) · [Cell 27 learnings](top_early_1121982622_11/learnings.md) · [Cell 28 learnings](top_early_1121982622_00/learnings.md) · [Cell 29 learnings](top_early_1285844343_01/learnings.md) · [Cell 30 learnings](top_early_1285844343_11/learnings.md) · [Cell 31 learnings](top_early_1285844343_00/learnings.md) · [Cell 32 learnings](top_early_1285844343_10/learnings.md)

[Pre-audit experiments archive](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05009f576a76329119a3a9cc2b0f3570338/reports/experiments/experiments.md)
