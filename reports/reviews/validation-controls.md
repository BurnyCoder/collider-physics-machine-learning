# Can shuffled training labels leave nonrandom rankings?

[Frozen follow-up protocol](validation-control-protocol.md) · [Original review](independent-review.md) · [Ordered inputs and scores](../../results/controls/README.md) · [Code](../../scripts/validation_control.py) · [Reproduction](../../docs/reproducibility.md#reproduce-the-shuffled-training-label-diagnostic)

**Motivation.** C1a failed its prespecified test AUC band at 0.574311. The direction of that result was known before this follow-up. Permuting training labels leaves the relationship between evaluation features and their true labels intact. Even an untrained scoring rule can produce above- or below-chance rankings. A uniform permutation of evaluation labels at fixed scores has mean AUC one half. [Derivation](../../paper/main.tex) · [Original record](../experiments/t1_c1a_top_shuffled_s42/experiment.md)

## Findings

Validation-only controls have 0 of 9 fits frozen and 0 assessments complete. The fixed endpoint is pending. This follow-up cannot change the original test decision.

B has no recorded outcome. No inference about recurrence is available.

Assessment time is unmeasured. The runs are local and serial. No cloud instance is scheduled.

## Fixed design

Panel A contains the first 32,000 original validation jets. Its filtered sensitivity keeps 31,615. Panel B consists of the next 32,000 eligible jets through original zero-based index 64,418. A rounded four-momentum match with training or any earlier validation row disqualifies a jet from B. Underlying events could still be shared. This is a new analysis of an existing development split.

Follow the [C1a recipe](../../configs/t1_c1a_top.yaml) on simulated [Top jets](https://zenodo.org/records/2603256). Use the coupled global-token network and smooth pair bias. No dropout. Preserve the split Muon rate 0.0005, auxiliary AdamW rate 0.0003 and respective decay coefficients 0.01 and 0.01. Use 4 microbatches of 32 per update, clip the gradient norm at 1, warm up for 200 updates, then decay by cosine. The only objective is binary classification by two-logit cross-entropy against the full permutation of training labels. Preserve repetitions in training. Each setting follows the earlier recipe to isolate the assignment, initialization and sampling interventions. No hyperparameters are tuned in this follow-up.

Evaluate the initialization but disallow its selection. The higher AUC on A at 1,000 or 2,000 updates selects the checkpoint, with an earlier tie break. Retain all states before computing B. **Primary outcome** is the latter fixed step on B, regardless of the choice on A. No temperature is fitted. The constant 0.5 predictor has AUC 0.5, log loss ln 2 and Brier loss 0.25 by definition.

| Cell | Training seed | Permutation seed | Status | A choice | Fit s | Assessment s | Final B AUC [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 42 | 1337 | Planned | — | — | — | — |
| 2 | 42 | 1338 | Planned | — | — | — | — |
| 3 | 42 | 1339 | Planned | — | — | — | — |
| 4 | 42 | 1340 | Planned | — | — | — | — |
| 5 | 42 | 1341 | Planned | — | — | — | — |
| 6 | 0 | 1337 | Planned | — | — | — | — |
| 7 | 1 | 1337 | Planned | — | — | — | — |
| 8 | 2 | 1337 | Planned | — | — | — | — |
| 9 | 3 | 1337 | Planned | — | — | — | — |

## Threats to inference

This is a fixed, short, one-dataset follow-up prompted by an anomalous control. The two slices share one cell. The training seed changes both model initialization and batch order. There is no full factorial interaction estimate. Panel B is outside this selection decision, within a previously used validation split. Jet fingerprints cannot establish event independence. Conditional uncertainty can understate variation when related events remain. Recurrence would refute a general guarantee of chance ranking under this intervention. It could not prove the absence of leakage or explain the original score uniquely. The architecture hypotheses still require fresh, controlled comparisons.
