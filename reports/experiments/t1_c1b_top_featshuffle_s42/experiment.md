# C1b · Permuted M2v2 inputs on Top

[Configuration](../../../configs/t1_c1b_top.yaml) · [Original record](../../../results/t1_c1b_top_featshuffle_s42.json) · [Replay](../../../results/_score_audit.json) · [Telemetry](../../../results/_provenance.json)

## Question and status

Break the correspondence between whole jets and test labels while preserving each jet internally. Validation remains unpermuted.

Passed the AUC band but made confident mistakes and had much higher log loss. The original mass and train-exclusion fields used the wrong input order. The corrected statistics are permutation diagnostics only. [Registered hypotheses](../../preregistration.md) · [Post hoc assessment](../../reviews/independent-review.md)

## Implementation

Evaluation only. Reused the M2v2 checkpoint at step 75,000. The test permutation seed was 1337.

## Observed test scores

Full sample 404,000 jets. Filtered sample 396,909 jets. Intervals use 500 class-stratified resamples of jets with checkpoint and calibration fixed. Exclude train removes inputs found in training. Filtered additionally excludes validation matches and later copies within test, then uses a temperature fitted on unique validation rows outside training. A dash denotes an unavailable or inapplicable statistic. [Metric definitions](../../standardized-methods-review.md) · [Masks](../../../results/_split_audit.json)

| Metric | Full | Full 95% CI | Exclude train | Filtered | Filtered 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 0.498891 | [0.497351, 0.500348] | 0.498967 | 0.498961 | — |
| AUC | 0.498575 | [0.496731, 0.500152] | 0.498660 | 0.498713 | — |
| NLL | 3.192615 | [3.180955, 3.204936] | 3.192213 | 3.191666 | — |
| NLL(T) | 2.727663 | [2.717774, 2.738111] | 2.727320 | 2.724027 | — |
| R50 | 1.99 | [1.98, 2.00] | 1.99 | 1.99 | — |
| R30 | 3.32 | [3.29, 3.36] | 3.33 | 3.33 | — |
| Brier | 0.464172 | — | 0.464091 | 0.464085 | — |
| ECE | 0.450642 | — | 0.450576 | 0.450573 | — |
| T | 1.179313 | — | 1.179313 | 1.180609 | — |
| ECE(T) | 0.440924 | — | 0.440857 | 0.440780 | — |

## Permutation alignment

**C1a failed** the registered 0.49–0.51 AUC band with 0.574311 [0.572659, 0.576131]. The training-label permutation had correlation -0.000528 with the original labels. Clean validation-prefix AUC moved from 0.373171 to 0.574382, and the higher value selected the checkpoint. Raw top probabilities spanned 0.49317–0.50905. NLL was 0.692786 versus 0.693147 for a constant half-probability. **C1b passed** with 0.498575 [0.496731, 0.500152]. Neither control can certify absence of leakage.

Correlation with the permuted source log odds is 0.9999999999. Using the actual input row for mass gives dCor 0.838147 and JSD 0.224487 in the target-zero group. This group mixes physical classes. Ignore the old JSON fields `mass_sculpting` and `test_metrics_dedup`. Use `mass` and `corrected_train_exclusion` in the replay instead.

## Example outputs

| Row | Target | Prediction | Raw P(class 1) | pT (GeV) | Mass (GeV) | N | Shown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | Top | 1.0000 | 602.77 | 198.89 | 49 | 40 |
| 30 | Top | Top | 0.9996 | 567.73 | 181.01 | 71 | 40 |
| 1 | QCD | Top | 0.9778 | 572.81 | 161.81 | 63 | 40 |
| 31 | Top | Top | 0.9263 | 641.19 | 179.47 | 78 | 40 |
| 2 | QCD | QCD | 0.0001 | 617.27 | 55.6 | 42 | 40 |
| 32 | Top | Top | 0.9999 | 552.26 | 172.29 | 58 | 40 |
| 3 | QCD | QCD | 0.0010 | 592.07 | 104.65 | 75 | 40 |
| 33 | Top | Top | 0.9993 | 582.25 | 176.29 | 46 | 40 |

Class-balanced lowest indices. Scores are rounded. For C1b the target identifies the original row, not the source class.

[Learnings](learnings.md) · [Original report, superseded interpretation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05009f576a76329119a3a9cc2b0f3570338/reports/experiments/t1_c1b_top_featshuffle_s42/experiment.md)
