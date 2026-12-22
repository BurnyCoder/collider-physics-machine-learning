# Can shuffled training labels leave nonrandom rankings?

[Frozen follow-up protocol](validation-control-protocol.md) · [Original review](independent-review.md) · [Ordered inputs and scores](../../results/controls/README.md) · [Code](../../scripts/validation_control.py) · [Reproduction](../../docs/reproducibility.md#reproduce-the-shuffled-training-label-diagnostic)

**Motivation.** C1a failed its prespecified test AUC band at 0.574311. The direction of that result was known before this follow-up. Permuting training labels leaves the relationship between evaluation features and their true labels intact. Even an untrained scoring rule can produce above- or below-chance rankings. A uniform permutation of evaluation labels at fixed scores has mean AUC one half. [Derivation](../../paper/main.tex) · [Original record](../experiments/t1_c1a_top_shuffled_s42/experiment.md)

## Findings

Validation-only controls have 1 of 9 fits frozen and 0 assessments complete. The fixed endpoint is pending. This follow-up cannot change the original test decision.

B has no recorded outcome. No inference about recurrence is available.

Assessment time is unmeasured. The runs are local and serial. No cloud instance is scheduled.

## Fixed design

Panel A contains the first 32,000 original validation jets. Its filtered sensitivity keeps 31,615. Panel B consists of the next 32,000 eligible jets through original zero-based index 64,418. A rounded four-momentum match with training or any earlier validation row disqualifies a jet from B. Underlying events could still be shared. This is a new analysis of an existing development split.

Follow the [C1a recipe](../../configs/t1_c1a_top.yaml) on simulated [Top jets](https://zenodo.org/records/2603256). Use the coupled global-token network and smooth pair bias. No dropout. Preserve the split Muon rate 0.0005, auxiliary AdamW rate 0.0003 and respective decay coefficients 0.01 and 0.01. Use 4 microbatches of 32 per update, clip the gradient norm at 1, warm up for 200 updates, then decay by cosine. The only objective is binary classification by two-logit cross-entropy against the full permutation of training labels. Preserve repetitions in training. Each setting follows the earlier recipe to isolate the assignment, initialization and sampling interventions. No hyperparameters are tuned in this follow-up.

Evaluate the initialization but disallow its selection. The higher AUC on A at 1,000 or 2,000 updates selects the checkpoint, with an earlier tie break. Retain all states before computing B. **Primary outcome** is the latter fixed step on B, regardless of the choice on A. No temperature is fitted. The constant 0.5 predictor has AUC 0.5, log loss ln 2 and Brier loss 0.25 by definition.

| Cell | Training seed | Permutation seed | Status | A choice | Fit s | Assessment s | Final B AUC [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1](../experiments/validation_c1a_s42_p1337/experiment.md) | 42 | 1337 | Fit frozen | 2000 | 534.0 | — | — |
| 2 | 42 | 1338 | Planned | — | — | — | — |
| 3 | 42 | 1339 | Planned | — | — | — | — |
| 4 | 42 | 1340 | Planned | — | — | — | — |
| 5 | 42 | 1341 | Planned | — | — | — | — |
| 6 | 0 | 1337 | Planned | — | — | — | — |
| 7 | 1 | 1337 | Planned | — | — | — | — |
| 8 | 2 | 1337 | Planned | — | — | — | — |
| 9 | 3 | 1337 | Planned | — | — | — | — |

## Did the labels change as intended?

Each training batch is checked against an independently indexed permutation before transfer to the optimizer. The trainable model sees only the four-vectors, type indicators and masks. The [tensor buffer copy](../../src/collider_ml/training/cuda_graphs.py) supplies targets to the cross-entropy calculation separately. Coincidental agreement is expected for binary targets. The original targets are used for these diagnostics, never as the loss target array. The repeated training seed requires identical initial tensors and an identical sequence of consumed rows.

| Cell | Rows | Count | Original top | Assigned top | Agreement | Pearson r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | full | 1,211,000 | 605,477 | 605,477 | 0.499736 | -0.000528 |
| 1 | consumed | 256,000 | 128,078 | 128,401 | 0.499676 | -0.000650 |

## Did validation selection matter?

| Cell | A at 0 | A at 1000 | A at 2000 | Chosen | Filtered choice | Selected B | B selected − final [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.363631 | 0.264519 | 0.426375 | 2000 | 2000 | — | — |

Filtered choice reapplies the same decision to retained A rows. The selected-minus-final interval holds the original A decision fixed and resamples B jointly. Reusing the final state gives exactly zero difference by construction.

## Comparison to earlier observations

The historical initialization screen reports 1,024 validation jets with unknown row IDs. The new comparison uses the first 1,024. Old values are a [historical transcription](../../results/_screening.json). Compare at the displayed precision. Exact historical batching and the SD convention are unverified. Here SD uses the population denominator and log odds are the two logits’ difference.

| Cell | Seed | Old AUC | Old SD | New AUC | New SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 42 | 0.34853 | 0.01798 | 0.34854 | 0.01798 |

For the shared cell, original and repeated panel A AUCs compare at step 1,000 from 0.373171 to 0.264519 and step 2,000 from 0.574382 to 0.426375. The rerun uses the corrected training source. No original row trace or untrained state is available to identify a cause of any difference.

## Resource observations

Local NVIDIA GeForce RTX 5070 Laptop GPU. No cloud cost. Fit wall time includes data preparation, checkpointing and the initial-state A replay. The training timer excludes setup and initial graph capture. The assessment timer includes uncertainty calculation. Peak allocation is the PyTorch high-water mark. Reservation, host RAM maxima and mean system CPU are sampled. Power and energy cost were not measured for each fit. A start step of zero means the fit was launched from initialization.

| Cell | Resumed at | Training s | Peak allocated GiB | Max sampled reserved GiB | Host RAM GiB | Mean CPU % | B peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 498.6 | 2.24 | 4.51 | 22.98 | 21.6 | — |

[Tensor states and examples](https://huggingface.co/BurnyCoder/collider-ml-validation-controls) · [Model collection](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb)

## Threats to inference

This is a fixed, short, one-dataset follow-up prompted by an anomalous control. The two slices share one cell. The training seed changes both model initialization and batch order. There is no full factorial interaction estimate. Panel B is outside this selection decision, within a previously used validation split. Jet fingerprints cannot establish event independence. Conditional uncertainty can understate variation when related events remain. Recurrence would refute a general guarantee of chance ranking under this intervention. It could not prove the absence of leakage or explain the original score uniquely. The architecture hypotheses still require fresh, controlled comparisons.
