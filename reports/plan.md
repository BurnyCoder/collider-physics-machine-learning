# Research plan and amendments

**29 December 2026.** The [independent review](reviews/independent-2026-12-29.md) covers the original predictions and a [fixed CPU validation sample](reviews/validation-sample-plan.md). The [run matrix](runs.md) separates both truncated coupling-only attempts from the planned pair-only fit. Keep all run IDs and defer new training.

**27 December 2026.** The [run matrix](runs.md) now distinguishes the [partial A3-Reg trace](../results/_partial_top.json) from the planned A1-Reg fit. The dated schedule below records intent. No full-length single-factor result is available for either run. The [independent CPU audit](reviews/cpu-audit.md) leaves training on hold.

The audit compares the original hypotheses with the [chronology and outcomes](reviews/cpu-protocol.md), checks [physics and optimization](reviews/cpu-methods.md) against upstream definitions, reconstructs [scores](reviews/cpu-metrics.md) from frozen predictions and checks the regenerated publication against the [starting inventory](reviews/cpu-coverage.tsv). Preserve the original registration, positive and negative results, plots and historical screenshots. Publish corrections alongside their sources. Treat inaccessible records and unreplicated calculations as open limitations.

**24 December 2026.** Both the [two-simulation QG comparison](reviews/qg-comparison.md) and the validation-only 32-cell [early Top factorial comparison](reviews/early-factorial.md) ([Review Pass 8](reviews/review-08-early-factorial.md)) are complete, verified, and published on GitHub and Hugging Face. Next, we execute the pre-specified full-horizon (`100,000`-update) single-factor Top ablations (`T1-A3-Reg` Coupling-only and `T1-A1-Reg` Pair-bias-only) under [full-ablation-plan.md](reviews/full-ablation-plan.md). Historical paused checkpoints stay untouched.

## Scientific question

On simulated jets, do explicit interactions between scalar and vector channels and a rest-frame particle-pair bias improve discrimination at fixed resources? A second question concerns complementary information in pretrained and symmetry-aware representations. We can test that second question only after matching preprocessing, standalone models and a strong ensemble. [Background](literature-review.md) · [Registered outcomes and failure rules](preregistration.md)

## Version history

1. [Registered design](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/771a068/reports/preregistration.md) covers normalization, gating, bias, class attention, optimizers, tail loss and the pretrained track. Preserve that file as written, including its assumptions. The contemporary [schedule](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/771a068/reports/runs.md) documents the original comparisons.
2. [Short validation screens](experiments/t1_stage1_screening/experiment.md) led to an extended slim model with a global token, joint normalization and a local Muon variant. M1 paused. Later regularization, offsets and schedule changes produced M2v3 after test results were already visible. The [full history](https://github.com/BurnyCoder/collider-physics-machine-learning/commits/main/) and [frozen measurements](summary.md) do not establish adaptive independence.
3. [Independent reanalysis](reviews/independent-protocol.md) reuses the saved predictions. It corrects score-to-row mapping, separates full and filtered test panels and identifies which hypotheses lack a valid comparison. The [review](reviews/independent-review.md) takes precedence over earlier interpretations. [Pre-audit plan](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05/reports/plan.md)

4. [Follow-up verification](reviews/validation-control-protocol.md) checks released weights against the archived outputs, including precision and linear probe diagnostics. A separate validation-only experiment investigates the shuffled-label failure. The [original run queue](runs.md) stays paused.

5. [Measured inputs and conditional rankings](reviews/input-sensitivity-plan.md) address numerical limits, simple observables, common support and residual ranking. The [validation-only JetClass source check](../docs/datasets.md#jetclass-validation-data) covers an untrained data path. These calculations cannot supply a missing ablation.
6. [Control replay](reviews/control-replay-plan.md) fixes a comparison of the first training loss with the assigned and original labels, followed by verification of every published control state. [Interval precision](reviews/precision-plan.md) fixes a larger resampling calculation on the original predictions and a separate paired-design sensitivity illustration. Both were added after seeing results and preserve the original decisions.


7. The [probe plan](reviews/probe-check-plan.md) fixes a comparison of the local definitions with FastJet contrib and of the learned validation penalty with fixed, permuted-target and intercept-only readouts. [Results and controls](reviews/probe-sensitivity.md) are reported for each available representation.
8. The [ablation plan](reviews/ablation-plan.md) fixes validation-only interventions on the original released extended classifiers. It separates the two coupling directions and the additive pair bias. It cannot replace an ablation that retrains each architecture.
9. After some positive scores in the first M2v3 shuffled-target readouts, the [permutation plan](reviews/readout-permutations-plan.md) fixes additional validation shuffles on every measured feature matrix. The [readout report](reviews/probe-sensitivity.md) retains the original draws. This checks how much the control depends on the shuffle while keeping the fitted classifier and test responses fixed.

## Before new confirmatory training

- Group equal jets, and related generator events where identifiable, before splitting. Hold back an independent, blinded sample. Preserve canonical results as a separate benchmark. Freeze preprocessing, seed list, tuning budgets, checkpoint rule, resource accounting and all stopping rules.
- Include a constant predictor, simple classifier using mass and multiplicity, matched PFN, tagged upstream recipe, wider model and compute-matched model. Repeat label permutations at fixed training horizons. Diagnose the effect of using real validation labels for selection.
- Test one intervention at a time and interactions among gates, pair maps, floor, readout, dropout, decay and horizon. Compare Lion, AdamW and the split optimizer after equal validation-only tuning. Include numerical stress tests of the trained models with joint and fixed references.
- Decide in advance which contrasts require simultaneous improvements in NLL and R50, which are exploratory and how to control family-wise error. Specify a scientifically relevant effect and power from independent pilot variance. Report each seed, joint paired uncertainty across fits and jets and the number of background events passing. If the study is too small, retain a descriptive conclusion.
- Evaluate the same architecture separately on QG and JetClass. For a transfer question, explicitly freeze or fine-tune the same weights on a target task, with from-scratch and domain-shift controls. For Track 2, compare coordinate flips with an unchanged model and compare fusion against standalone and validation-only stacked models. Verify foundation-model training overlap.
- Publish failed runs, resource ceilings and negative results. The [matrix](runs.md) distinguishes tested implementations from plans. This is a design for future work, not a change to the original decision rule.

[NeurIPS reporting guidance](https://neurips.cc/public/guides/PaperChecklist) · [Avoiding ML pitfalls](https://arxiv.org/abs/2108.02497) · [Study progress](progress.md)


## Additional QG checks during review

The [same-width comparison](reviews/qg-comparison-plan.md) uses the already chosen B5a recipe on a new trajectory. The separate [generalization check](reviews/generator-plan.md) freezes both Pythia fits and changes the evaluation simulation, holding features, training, calibration and numerical cuts fixed. These leave architectural attribution, repeated seeds, JetClass and detector validation open.

<!-- BEGIN qg -->
On 200,000 Pythia jets, raw log loss was 0.370976 for M4a and 0.370019 for the fresh same-width slim model. M4a minus slim was +0.000957 [+0.000538, +0.001411] nats per jet. The lower observed loss for slim contradicts the directional prediction. Both endpoints favor slim. Applying the same M4a weights to 200,000 Herwig jets changed raw loss by +0.239453 [+0.234955, +0.243910] nats relative to Pythia. The lower observed loss for Pythia agrees with the directional prediction. Both endpoints favor Pythia. On Herwig, M4a minus slim was +0.006863 [+0.006260, +0.007466] nats. The change in this gap was +0.005906 [+0.005161, +0.006631] nats. Brackets show pointwise 95% resampling intervals for fixed classifiers. They quantify finite-sample variation within the simulations. They omit training variability and uncertainty about the simulators’ agreement with real jets. [Design, data and contrasts](reviews/qg-comparison.md)
<!-- END qg -->

## Separating dependence from learning

The [early Top training comparison](reviews/early-factorial-plan.md) changes two components independently throughout optimization, in addition to the earlier [fixed-weight interventions](reviews/ablation-plan.md). The [results and schedule](reviews/early-factorial.md) keep every combination visible by seed. The prior benchmark results are already known. No future checkpoint is selected on these jets. The blocked comparisons address early optimization under the fixed recipe. They leave the original multi-seed test open.
