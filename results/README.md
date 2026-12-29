# Reading the evidence

Start with the [observed scores and paired differences](../reports/summary.md), [independent CPU checks](../reports/reviews/cpu-audit.md) and [earlier review](../reports/reviews/independent-review.md). The raw files are preserved to allow a comparison with the historical analysis.

| Source | Scope and limitations |
| --- | --- |
| [CPU validation sample](_validation_sample.json) | Raw logit pairs at fixed source indices, release hashes and comparison flags. [Selection and tolerance](../reports/reviews/validation-sample-plan.md) · [Results and limits](../reports/reviews/independent-2026-12-29.md). This sample neither replaces archived scores nor enters fitting or test selection. |
| [First A3-Reg log](_partial_top.json) · [Second attempt](_partial_top_followup.json) | Separate training trajectories under the [same recipe](../configs/t1_a3_reg_no_lund_bias.yaml). Recreate with [the extractor](../scripts/archive_partial_top.py) on the original local logs, adding `--followup` for the second ID. Its null validation step means no validation row was observed. Neither log establishes a stopping cause or a test score. |
| [Independent numerical checks](_cpu_metrics.json) | [Calculation rules](../reports/reviews/cpu-metrics.md), discrepancies in the historical M2v2 marginal bootstrap and C1b mass alignment, array hashes and agreement by family. Counts include dependent scalar comparisons. |
| [Frozen predictions and masks](frozen/README.md) · [manifest](frozen/manifest.json) | Recovered validation/test logits and targets for every released test evaluation. Hashes are audit-time bindings. The original prediction files lack per-event and checkpoint identifiers. |
| [Split audit](_split_audit.json) | Zenodo file checksums, reconstructed source checks, within- and cross-split matches, label counts, input lengths, panel checksums and training shuffle check. |
| [Score audit](_score_audit.json) | Full and filtered estimates and confidence intervals. Use `estimate` for an observed value, `mean` for the bootstrap mean, and `ci95_low/high` for the percentile interval. The paired sign is always M2v3 minus comparator. |
| [Provenance](_provenance.json) | Compact original training traces, validation checkpoints, restarts, hardware summaries and immutable Hub revisions with verified weight digests. Training entries are step, logged loss, and the next scheduled learning rate. A restart can repeat a step. |
| [Top epochs](_top_epochs.json) | Epoch labels aligned with each training and validation record above, file and generator state digests, and a [conditional reconstruction of training visits](../reports/reviews/training-records.md). Histogram index gives the number of visits through the selected step. Each value counts dataset row indices, including rows with repeated inputs. |
| [Input domain](_input_domain.json) and [conditional AUC](_conditional_auc.json) | Reconstructed particle and jet kinematics, cutoff membership, limited precision and ranking under common support restrictions. [R check](_auc_crosscheck.tsv) · [Interpretation](../reports/reviews/input-sensitivity.md) |
| [Mass verification](_mass_crosscheck.json) | Separate U-statistic, histogram and fixed-efficiency calculations. These compare with corrected feature assignments. |
| [JetClass source verification](_jetclass_audit.json) | Retained validation jets and attributes compared to the official ROOT source. This is separate from the model comparisons. |
| [Probe targets and predictions](probes/README.md) | Historical and FastJet definitions, auxiliary regression checks and [predefined sensitivity contrasts](../reports/reviews/probe-sensitivity.md). |
| [Validation-only controls](controls/README.md) | Known permutation and consumed order, selection and assessment scores, fixed and selected states and uncertainty. Keep [the original decision](../reports/reviews/independent-review.md) and [the new analysis](../reports/reviews/validation-controls.md) separate. |
| [Resource samples](resources/) · [first quarter](resources/qg-progress.json) | [Hardware coverage and validation progress](../reports/experiments/resource-use.md). Each gzip archive contains a run identifier and UTC samples with CPU and GPU percentages and memory in bytes. The two QG attempts are separate. |
| [Paired Top scores](_direct.json) · [draws](_direct_draws.npz) | [Post hoc comparison of each local Top baseline](../reports/reviews/direct-comparisons.md). Each array is named by panel and fitted model. The first axis follows the JSON field list and the second is the shared draw index. [Verification](../docs/reproducibility.md#reproduce-the-direct-top-comparisons) |
| [Rejection precision](_precision.json) · [all draws](_precision_draws.npz) · [R power check](_power_reference.tsv) | [Post hoc comparison](../reports/reviews/precision.md) of numerical uncertainty across resampling seeds and an idealized paired test design. Array axes are block, draw, comparator and metric in the order stated in the JSON file. |
| [Historical pairs](_paired_comparisons.json) | Original full-sample summaries. `p_gt_zero` is a fraction of bootstrap draws above zero. It is neither a null p-value nor a posterior probability. |
| [Historical curves](_training_curves.json) | Earlier export. Current charts read the more complete [telemetry](_provenance.json). |
| [Early screens](_screening.json) | Historical validation and untrained-model tables transcribed from the [screening report](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05/reports/experiments/t1_stage1_screening/experiment.md) and [C1a report](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05/reports/experiments/t1_c1a_top_shuffled_s42/experiment.md). Missing primary predictions preclude independent replay of those particular screens. |
| [Reference figures](_literature.json) · [additional published tables](_comparison_tables.json) | Published comparisons with table identifiers, approximate parameter counts and source-specific uncertainty. [Links and comparability](../reports/state-of-the-art-review.md) |

The [review inventory](_review_scope.json) records original paths and Git blob IDs. Recreate the list with `git ls-tree -r cdb1a05`. Scope and limits are in the [independent review](../reports/reviews/independent-review.md).

[Reproduction from pinned weights](replay/README.md) records output differences, continuous precision checks and changed decisions.


## Corrections that matter when consuming the original run files

- `t1_*.json` are historical experiment outputs. Their embedded display names and absolute checkpoint paths reflect those runs. Use [the index](../reports/experiments/experiments.md) for updated interpretations. A `test_metrics_dedup` field generally excludes train matches only. It does not remove validation overlap or later test copies. A short-prefix `overlap_audit` is insufficient evidence of independence.
- For [C1b](t1_c1b_top_featshuffle_s42.json), the original `mass_sculpting` and `test_metrics_dedup` are **invalid for the permuted feature sources**. The labels stay at the target rows. The jets, masses and exclusion mask must follow the permutation. Use `runs.t1_c1b_top_featshuffle_s42.mass` and `corrected_train_exclusion` in the [score replay](_score_audit.json). The original full classification scores remain reproducible. Even corrected, that target-zero group is not pure QCD.
- `filtered` excludes train and validation matches and retains the first remaining copy per test input. It recalibrates on unique validation inputs outside training. It does not remove data from the historical training or checkpoint-selection procedure. `false_positives` rounds the effective tail count implied by interpolated rejection.
- The [code](../scripts/audit_scores.py) recomputes loss, classification, confidence and ranking metrics from logits, then calls the project’s mass estimator on independently reconstructed jet masses. It does not fit the original networks or regenerate historical probes. The original boost summaries omit flip counts, and some omit probability errors. Do not infer missing values from unchanged accuracy.

[Data details](../docs/datasets.md) · [Rebuild guide](../docs/reproducibility.md) · [Frozen cohort loader](../src/collider_ml/publication/data.py)

## Validation-only ablations

[Protocol](../reports/reviews/ablation-plan.md) · [Results and controls](../reports/reviews/ablations.md) · [Verification](../docs/reproducibility.md#fixed-weight-interventions)

A completed classifier adds `ablations/<key>.json` and `ablations/<key>.npz`. Each numerical array contains two raw logits per validation jet. Its name is the [intervention](../src/collider_ml/evaluation/ablation.py), where `pair`, `sv` and `vs` refer to the additional pair bias and two cross-projections. A plus sign joins simultaneous removals. The JSON gives all multipliers, logit digests, example probabilities, resource measurements, metric estimates and approximate pointwise intervals. These data are derived from the [same attributed sources](frozen/README.md) and have no test endpoint.


The [QG follow-up](qg_followup/README.md) contains the separate same-width comparison and input records for a generator-shift test. Check the [release status](../reports/reviews/qg-comparison.md) before expecting fitted states or external predictions. B5a's paused trajectory and the original M4a scores remain separate.

[Early Top training](early_top/README.md) has a separate validation panel, seed schedule and endpoint for each combination of two components. [The table](../reports/reviews/early-factorial.md) preserves pending rows. Its contrasts concern training from initialization. The [intervention results](../reports/reviews/ablations.md) use previously fitted networks.

## Incomplete full-length Top ablation

[`_partial_top.json`](_partial_top.json) records the last logged training step and the complete validation rows available for A3-Reg, limited to loss, ranking, counts and timing. It contains no test scores or weights. [The extractor](../scripts/archive_partial_top.py) reads the original local log with `uv run --frozen python scripts/archive_partial_top.py logs`. The file digest identifies that private input. The public extract alone cannot verify the rest of the trajectory or the reason logging stopped.

## Top source matches

[Grouped indices](frozen/top_source_groups.npz) · [Coverage, overlap and scores](_source_overlap.json) · [Protocol and analysis](../reports/reviews/top-source-overlap.md)

The [training-match decomposition](_overlap_loss.json) preserves full-test and within-class values for matches and remaining rows. Standardized means restore the test class proportions. The separate validation block describes assigned-label coefficients for the shuffled controls, in percentage points. The sensitivity array omits each label permutation in the given seed order. [Interpretation and independent verification](../reports/reviews/overlap-loss.md)

Concatenate train, validation and test in that order. The integer arrays `full`, `truth`, `three` and `lead` are distances in rows to the first occurrence of the whole input, positive-energy signal truth tuple, three leading constituent four-vectors and single leading four-vector respectively. A zero means a first occurrence and −1 denotes an unavailable truth key. The archive includes the file's `ttv` field, Boolean eligibility, nonzero truth status and two flags for departures from leading transverse momentum order. All arrays are audit metadata. The model input does not include them. Scores are computed from the existing frozen logits. Neither of the original exclusion masks has been replaced.
