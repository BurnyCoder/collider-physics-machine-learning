# Independent scientific review of the collider jet-tagging study

**22 December 2026 · Recommendation on the original claims — reject pending new evidence.** The revised work is suitable as an exploratory benchmark and reproducibility report. I would not accept a claim of confirmed architectural superiority, exact numerical invariance, absence of leakage or a new state of the art. My confidence is high about the arithmetic and the missing experimental contrasts, moderate about historical execution, and low about the cause of the failed training control.

**What survives.** On the same simulated Top jets, the selected M2v3 checkpoint ranks jets better and incurs less log loss than the wider slim baseline. Both differences survive stricter overlap filtering. The evidence for improved background rejection is sensitive to the comparison and sample policy. This is a result about particular fitted models. Neither the repeated jet rows nor thousands of bootstrap resamples are independent training runs.

[Registered design](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/771a068/reports/preregistration.md) · [Independent replay plan](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/16af6aef49a8a5e402d0bce2315f6bc673c8d1c2/reports/reviews/independent-protocol.md) · [All scores](../summary.md) · [Revised paper](../paper.pdf) · [Reproduction commands](../../docs/reproducibility.md)

## Scope and evidence quality

<!-- BEGIN scope -->
The [original tree](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/cdb1a05009f576a76329119a3a9cc2b0f3570338) has 152 tracked paths, including 7 earlier reviews excluded from the analysis. The [inventory](../../results/_review_scope.json) records each path and Git blob. The [matrix](../runs.md) covers 31 configurations. The [replay](../../results/_score_audit.json) covers all 8 test evaluations, 64 stored examples and 7 distinct released models. The [input audit](../../results/_split_audit.json) verifies 23 raw benchmark files.
<!-- END scope -->

I used the preregistration, source files, experiments, cached data, logs, released weights and primary literature, excluding prior audit conclusions. I treated historical summaries as claims to test. Registration precedes the [first committed test evaluation](https://github.com/BurnyCoder/collider-physics-machine-learning/commit/041b62e). That chronology cannot establish the date of every local analysis. The replay plan was written after the original results were visible. Its new analyses are post hoc.

**Strengths.** The public prediction arrays permit direct paired checks. The upstream backbone is available for a weight-transfer test. The study has a width control, an inexpensive learned baseline, label and input perturbations, a second simulated task, finite-precision measurements, early negative results and a record of incomplete runs. These are useful even when a control fails. The most valuable contribution is the combination of implementation, transparent comparison and reusable evidence.

**Verification limits.** The [manifest](../../results/frozen/manifest.json) binds recovered predictions at review time. It does not repair missing contemporaneous row IDs and checkpoint hashes. Matching labels alone would be insufficient. I additionally checked data ordering, source and model identities, selected validation prefixes, scalar scores, saved examples and the C1b permutation. [Release verification](../../scripts/audit_provenance.py) compares Hub weights tensor by tensor with trusted local best checkpoints and checks configs, examples and metric JSON. This establishes consistency of available copies. It cannot prove the identity of every historical input, that no training outside the logs occurred or that a run was blinded. Most early screens and the reported untrained-model subset lack the raw outputs needed for verification. Unexecuted variants and arbitrary hardware combinations were not validated end to end.

## 1. Quantitative reproduction

<!-- BEGIN contrasts -->
Across 404,000 Top test jets, M2v3 scored **94.295%** accuracy and **0.987298** AUC, versus **94.168%** and **0.986720** for B2. M2v3 took 6.57 recorded training hours to B2’s 4.59. The following differences use the same test rows for both models. Brackets give 95% percentile intervals over 2,000 class-stratified paired bootstrap draws. They condition on these checkpoints and temperatures.

| M2v3 minus | Sample | NLL | AUC | R50 | R30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B2 | full | -0.003089 [-0.003481, -0.002686] | +0.000578 [0.000506, 0.000648] | +42.27 [0.00, 84.35] | +53.36 [-335.91, 506.96] |
| B2 | filtered | -0.003050 [-0.003439, -0.002643] | +0.000569 [0.000495, 0.000640] | +41.50 [2.62, 83.75] | +83.38 [-315.84, 556.64] |

At the main full-sample operating points, approximately 352 and 86 background jets survive out of 201,914. For example, R50 = 201,914 / 352 = 573.62. A change of one surviving background jet at R30, holding the cut calculation fixed, would move the ratio from 2347.84 to 2320.85. The actual bootstrap recalculates the signal-efficiency cut in every draw.
<!-- END contrasts -->

The [independent scorer](../../src/collider_ml/evaluation/evidence.py) and [analysis script](../../scripts/audit_scores.py) recompute accuracy, tie-aware AUC, operating points, stable likelihoods, Brier scores, calibration, backgrounds and the saved example checks. The [pipeline bootstrap](../../scripts/compute_paired_bootstraps.py) in a separate result directory also reproduced the entire original [comparison JSON](../../results/_paired_comparisons.json) exactly. The new intervals are **pointwise**, paired by jet within class and conditional on the trained checkpoints and fitted temperatures. The complete [results table](../summary.md) includes B1 and M2v2, accuracy, raw and calibrated loss, numerical discrepancies and alternative exclusions.

The sign is M2v3 minus comparator. A negative loss difference favors M2v3. Its full-sample R50 interval against B2 touches zero, its R30 interval includes both signs, and the filtered R50 lower bound is positive. Reporting just the filtered result would hide sensitivity to the analysis choice. The primary evidence is also incomplete across seeds. The earlier proxy significance calculations in the [historical README](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05/README.md) cannot be interpreted as family-adjusted tests. A bootstrap mean is not the observed contrast, the fraction of resamples with a positive difference is not a p-value, and a normal tail extrapolation is particularly fragile for sparse rejection ratios. [Definitions and statistical references](../standardized-methods-review.md)

## 2. Major threats to validity

### Critical — the Top splits are not disjoint

<!-- BEGIN splits -->
| Task | Split | Class 0 | Class 1 | Over cap | Repeat rows | In train | In val | Retained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top | train | 605,523 | 605,477 | 134 | 7,363 | — | — | 1,203,637 |
| Top | val | 201,503 | 201,497 | 43 | 814 | 4,692 | — | 397,494 |
| Top | test | 201,914 | 202,086 | 48 | 795 | 4,727 | 1,569 | 396,909 |
| QG | train | 800,000 | 800,000 | 58 | 0 | — | — | 1,600,000 |
| QG | val | 100,000 | 100,000 | 9 | 0 | 0 | — | 200,000 |
| QG | test | 100,000 | 100,000 | 7 | 0 | 0 | 0 | 200,000 |
<!-- END splits -->

Counts are rows. Repeat rows are later copies within a split. Membership categories can intersect, so their counts cannot simply be subtracted. The [source reader](../../scripts/audit_splits.py) verifies checksums, every label, all converted four-vectors, QG particle annotations and row order against [Top](https://zenodo.org/records/2603256) and [QG](https://zenodo.org/records/3164691). The Top split tag and generator-level target four-vector are excluded. [Exact, rounded and capped checks](../../results/_split_audit.json) agree on the reported overlap counts. No conflicting classes were found for matched fingerprints. Absence of such conflicts does not imply sample independence.

The original train-only mask leaves validation overlap and repeated test inputs. I repeated the comparison after removing either earlier match and all later copies, with a temperature fitted on unique non-training validation inputs. The persistence of the AUC and loss differences argues against the narrow explanation that these differences arise entirely from the identified repeated test rows. Training and validation selection remain exposed. The overlap is real even if the change in aggregate performance is small. Undetected near matches, correlated events and population shifts remain possible. For confirmation, group by generator/event identity or conservative fingerprints **before** fitting and reserve untouched evaluation data. [Dataset analysis](../../docs/datasets.md)

### Critical — a prespecified negative control failed

<!-- BEGIN controls -->
**C1a failed** the registered 0.49–0.51 AUC band with 0.574311 [0.572659, 0.576131]. The training-label permutation had correlation -0.000528 with the original labels. Clean validation-prefix AUC moved from 0.373171 to 0.574382, and the higher value selected the checkpoint. Raw top probabilities spanned 0.49317–0.50905. NLL was 0.692786 versus 0.693147 for a constant half-probability. **C1b passed** with 0.498575 [0.496731, 0.500152]. Neither control can certify absence of leakage.

C1a still scores 0.574308 AUC after exclusions. Its log-odds standard deviation was 0.005960. Spearman correlations of its score with mass and length were 0.0736 and 0.0855. The recorded validation temperature was 0.03259.

C1b log-odds correlate 0.9999999999 with the permuted M2v2 values. Realigning the original train-exclusion mask changes its AUC from 0.498569 to 0.498660. Using the shuffled jet’s mass changes label-zero distance correlation from 0.0000 to 0.8381.
<!-- END controls -->

The permutation check in [C1a](../experiments/t1_c1a_top_shuffled_s42/experiment.md) finds no large residual correlation of permuted and original labels. Yet the model was selected on clean validation AUC after a short run. Very weak variation in near-constant scores can still order jets, and clean-label selection can preferentially retain an advantageous sign. Positive temperature scaling can magnify confidence but cannot explain a change in rank order. These explanations are compatible with the failure. Neither the operating band nor the preregistered interpretation may be relaxed after seeing it. The model, data, selection and randomization must be examined separately. A failure is not proof of malicious leakage. Passing C1b tests a different null and does not rescue C1a.

[C1b](../experiments/t1_c1b_top_featshuffle_s42/experiment.md) intentionally breaks correspondence between a complete jet and its target. The original code permuted features but indexed masses and the exclusion mask by the unpermuted target. The corrected diagnostics use source-jet indices. Even after correction, label-zero rows no longer select genuine background jets. **Never interpret this control’s correlation or divergence as QCD sculpting.** The full unfiltered discrimination result is unaffected. See [the corrected source mapping](../../results/README.md).

### Major — the tested comparison changed

The logged selection statistic is validation ROC AUC, on prefixes that differ by run. It is not test NLL, calibrated NLL or R50. The [training traces](../../results/_provenance.json) support the reported best steps. M2v2's test results were visible before the [regularized recipe and control results](https://github.com/BurnyCoder/collider-physics-machine-learning/commit/92e04a4). [M2v3 and the baseline configurations](https://github.com/BurnyCoder/collider-physics-machine-learning/commit/97d7d6f) precede [B1](https://github.com/BurnyCoder/collider-physics-machine-learning/commit/5585e94) and [B2](https://github.com/BurnyCoder/collider-physics-machine-learning/commit/1ee40cb). Even if every checkpoint was selected without test scores, repeated study-level use of the benchmark precludes a fresh confirmatory test.

B1 and B2 are valuable width controls. They use local regularized Muon recipes. They are not replications of the published Lion training schedule. B2 is close in parameter count, with a different scalar width and computational cost. M2v3 adds both coupling and a pair pathway. Relative to M2v2 it also changes floors, regularization and schedule. Runtime is unequal. The [M2v2](../experiments/t1_m2_c2_top_muon_s42/experiment.md) and [M1](../experiments/t1_m1_top_s42/experiment.md) restart histories introduce additional uncertainty. Equal seed labels do not imply identical random draws across architectures. The PFN uses a different representation and budget. No single-factor benefit or optimized-baseline ceiling can be inferred.

### Major — post-selection and incentives

A favorable AUC cannot replace the registered co-primary endpoints. A short validation screen cannot turn into a test falsification. A reported advantage over a literature central value cannot stand in for a matched evaluation. Choosing the most favorable split policy, calling additional test reuse independent or excluding a failed control would inflate the impression of success. All of these risks matter here. I found no direct evidence of intentional fabrication, altered truth labels for the main runs, direct model access to the excluded truth fields, or optimization of the test metric inside the inspected training loop. This is a supervised classification study without an RL reward. The relevant risks are leakage, metric substitution, adaptive experiment selection, omitted denominators and selective presentation. Evidence of intent is unavailable. No claim of an absence of p-hacking follows.

## 3. Decisions under the original hypotheses

Read the [original decision table](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/771a068/reports/preregistration.md) literally before interpreting a result. Failure to perform a comparison is different from observing a negative effect. A non-significant difference would also require an equivalence margin and an appropriate test to support equivalence.

| Hypothesis and registered contrast | Available evidence | Decision |
|---|---|---|
| H1a, direct coupling. M1 vs capacity-matched B2 and A1 without coupling, co-primary Top test NLL and R50 | M1 is incomplete. M2v3 vs widened B2 changes both coupling and interaction bias. [A1 evidence](../experiments/t1_stage1_screening/experiment.md) is early validation only. | Untested at the requested endpoints. No causal attribution. |
| H1b, per-grade pre-normalization vs A2 | Early validation disfavored the variant. No final M1/A2 test scores or paired promotion study. | Screening non-promotion. No test falsification. |
| H2, rest-frame bias vs A3 without bias and A4 detector bias, plus generalization and boost tests | No complete single-factor comparison. M2v3 misses the strict FP32 relative-logit bound. No matched A4 sweep. [M4a](../experiments/t1_m4a_qg_exp_muon_reg_s42/experiment.md) trains anew with PID on a separate task, [B5a](../experiments/t1_b5a_qg_exp_muon_reg_s42/experiment.md) paused. | Strict numerical target fails. Comparative advantage and generalization untested. |
| H3, class attention vs A5a global token | Early validation favored the global token. Auxiliary local-neighbor and full test comparisons absent. | Screening non-promotion. No test falsification. |
| H4, val-selected block optimizer vs Lion with paired initializations and matched search | No full learning-rate and decay sweep, independent seed pairs, or matched final Lion comparison. | Untested. No optimizer attribution. |
| H5, tail loss vs cross-entropy, R30 with rejection, calibration and sculpting guardrails | The evaluated runs use cross-entropy. The historical surrogate differed from the registered formula. | Untested. The prospective fix supplies no empirical effect. |
| H6a, OmniLearned with and without view averaging | [Configs](../runs.md) and wrapper only. | Untested. |
| H6b, fusion vs both components and validation-fitted logistic stacking | No fitted fusion, matched stacking or repeated-seed study. | Untested. |

The plan calls for five independent Track 1 training seeds and three for Track 2, paired or Welch tests and Holm control over six primary tests. The subhypotheses and multiple co-primary outcomes leave the family and decision logic ambiguous. No reported architecture contrast has the necessary replication. An event bootstrap cannot supply those degrees of freedom. Predefine the primary contrasts, equivalence or noninferiority margins, minimally important effects, pairing, missing runs and multiplicity before collecting fresh confirmation data. Use pilot variability independent of the confirmatory test to size that study. [Statistical rationale](../standardized-methods-review.md)

## 4. Mathematical and engineering review

* **Geometric claim.** The [derivation](../../docs/architecture.md) requires a future timelike total, fixed constituents and consistent reference-vector treatment. The three distinct labeled references reduce the symmetry when fixed. Detector features, truncation and numerical safeguards matter. The boost and single-body arithmetic are promoted to double, while the normal pair stage is single precision. A chord between unit vectors replaces explicit angle evaluation. Negative numerical constituent mass squared is clipped. The pair variables have an exact relation in the ideal massless limit. A complete all-pairs calculation is not a Lund declustering. Report the [measured drift](../summary.md), also in probabilities. Relative errors are unstable near zero logits. The original boost summaries do not record the decision-flip counts in the historical prose.
* **Implementation fidelity.** The [common-weight comparison](../../tests/test_scientific_contract.py) is stronger than equating two copies of a modified class. It checks the upstream slim map at zero initialization. The final zero projection blocks initial gradients to the preceding pair encoder and per-head gates. The final vector pre-activation rows sit inside a trainable fused matrix. A trainable flag cannot certify nonzero data gradients. Per-grade normalization and end-only class attention differ from the selected architecture. See [upstream](https://github.com/heidelberg-hepml/lgatr) and [model code](../../src/collider_ml/models/coupled_slim.py).
* **Optimizer and derivatives.** Finite Newton–Schulz steps approximate a polar factor. They do not enforce an exact equal-norm or conditioning guarantee. The [source comparison](../../docs/architecture.md) distinguishes logical projections from representation types. [Derivative tests](../../tests/test_derivatives.py) exposed an incorrect signed-log derivative at zero and AdamW step accounting when a parameter skips gradients. The saved auxiliary states do not show evidence of unequal steps in the evaluated runs. The derivative change preserves inference. A counterfactual training effect is unknown.
* **Evaluation integrity.** [Score tests](../../tests/test_audit_regressions.py) cover extreme logits and invalid panels. [Evidence tests](../../tests/test_evidence.py) check independent definitions. [The repaired loss](../../src/collider_ml/training/losses.py) uses the negative count in each microbatch and the registered softplus normalization. It is a hard-negative surrogate. Cross-entropy does not optimize the ROC uniformly. [Score contracts](../../src/collider_ml/evaluation/metrics.py) distinguish observed points, uncertainty, missing outcomes and undefined tests.
* **Restart and provenance.** The old iterator reconstructed sample order incorrectly after mid-epoch interruption. New saves bind training configuration, panel contents, pre-epoch RNG and batch position. [Restart tests](../../tests/test_resume_order.py) exercise a boundary and recovery from interrupted writes. Historical checkpoints do not gain these guarantees retroactively. [Code and replication limits](../../docs/reproducibility.md)
* **Interpretability.** The [probe fits](../../src/collider_ml/evaluation/diagnostics.py) use frozen representations and validation-fitted linear regression with internal tuning. The approximate axes, pre-scaling and repeated observations limit interpretation. Accessible information is not causation. The background-mass diagnostics show sensitivity to mass, without proving utility in a search, decorrelation, or an unbiased full-sample correlation estimator.
* **Presentation.** The [figures](../../assets/figures/) distinguish operating points, paired intervals, validation time series, local scores and literature rows. A truncated time-series axis is explicitly a zoom. Missing models are never zero-valued bars. The [static explorer](https://burnycoder.github.io/collider-physics-machine-learning/) and [local monitor](../../src/collider_ml/dashboard/) have different data sources. Sample displays show example jets, not an independently selected performance test.

## 5. Decision and decisive follow-up

**Soundness.** Good evidence for the narrow paired arithmetic. Serious validity problems for the registered scientific conclusions. **Originality.** The particular coupling, rest-frame bias and controlled local comparison are of interest. Pair attention, Lorentz-equivariant backbones and matrix optimization have extensive [prior art](../literature-review.md). **Significance.** The large benchmark makes small conditional effects measurable. The single training seed, selection history and sparse rejection tail limit generality. **Clarity and reproducibility.** The original record omitted key inputs and mixed projections with evidence. The revised [data guide](../../results/README.md), public predictions and [run ledger](../experiments/experiments.md) improve the ability to check estimates. The evidence does not justify a deployment claim.

The highest-value follow-up is to vary the training-label permutation while holding model initialization, batch order and optimizer fixed, score the untrained model and fixed training horizons, and separate clean validation selection from assessment. A new performance study also needs disjoint groups before fitting, untouched test data, matched tuning and resource reporting, a crossed coupling-by-bias ablation, a detector-frame alternative, a precision check, seed sensitivity and a generator shift. Do not select the best fresh result and reuse it for confirmation. [Plan](../plan.md) · [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist) · [ML pitfalls](https://arxiv.org/abs/2108.02497)

<!-- BEGIN supplement -->
The [post hoc follow-up](validation-control-protocol.md) separates reproduction of the existing models from a fixed validation-only experiment investigating the shuffled-label anomaly.
<!-- END supplement -->
