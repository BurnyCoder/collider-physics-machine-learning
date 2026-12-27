# C1a · Shuffled training labels on Top

[Configuration](../../../configs/t1_c1a_top.yaml) · [Original record](../../../results/t1_c1a_top_shuffled_s42.json) · [Replay](../../../results/_score_audit.json) · [Telemetry](../../../results/_provenance.json) · [Pinned weights](https://huggingface.co/BurnyCoder/collider-ml-t1-c1a-top-shuffled-s42/tree/c583a60c0ce4c74ab37a8d12d21ae510fca43e9e)

## Question and status

Permute the training targets while keeping validation and test labels intact. Chance associations can remain.

Failed the registered AUC band. Tiny variation in nearly constant probabilities can carry ranking information. Validation-based selection can favor a positive sign. The data do not identify a unique cause or establish freedom from leakage. [Registered hypotheses](../../preregistration.md) · [Post hoc assessment](../../reviews/independent-review.md)

## Implementation

12 blocks, 8 heads, 32 vector and 96 scalar channels, dropout 0. 2,327,284 parameters, 2,310,900 trainable. FP32 cross-entropy training with seed 42, SplitBlockMuon at 0.0005, decay 0.01 with auxiliary AdamW at 0.0003, decay 0.01. Microbatch 32 × 4 accumulated batches. Linear warmup over 200 updates, cosine schedule planned for 2,000 steps. Validate every 1,000 steps on the first 32,000 validation jets. The highest logged validation AUC selected step 2,000. The last saved step is 2,000. The selected checkpoint scored 0.573368 AUC on full validation. Recorded training time 473.80 s, highest logged PyTorch peak allocation 2.229 GiB. The allocation counter excludes reserved but unused memory.

## Observed test scores

Full sample 404,000 jets. Filtered sample 396,909 jets. Intervals use 500 class-stratified resamples of jets with checkpoint and calibration fixed. Exclude train removes inputs found in training. Filtered additionally excludes validation matches and later copies within test, then uses a temperature fitted on unique validation rows outside training. A dash denotes an unavailable or inapplicable statistic. [Metric definitions](../../standardized-methods-review.md) · [Masks](../../../results/_split_audit.json)

| Metric | Full | Full 95% CI | Exclude train | Filtered | Filtered 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 0.543500 | [0.542416, 0.544660] | 0.543543 | 0.543470 | — |
| AUC | 0.574311 | [0.572659, 0.576131] | 0.574352 | 0.574308 | — |
| NLL | 0.692786 | [0.692776, 0.692794] | 0.692785 | 0.692786 | — |
| NLL(T) | 0.687486 | [0.687195, 0.687731] | 0.687476 | 0.687488 | — |
| R50 | 2.48 | [2.47, 2.50] | 2.49 | 2.49 | — |
| R30 | 4.54 | [4.48, 4.59] | 4.53 | 4.53 | — |
| Brier | 0.249819 | — | 0.249819 | 0.249819 | — |
| ECE | 0.042179 | — | 0.042222 | 0.042148 | — |
| T | 0.032590 | — | 0.032590 | 0.032450 | — |
| ECE(T) | 0.004837 | — | 0.004872 | 0.004684 | — |

## Control check

**C1a failed** the registered 0.49–0.51 AUC band with 0.574311 [0.572659, 0.576131]. The training-label permutation had correlation -0.000528 with the original labels. Clean validation-prefix AUC moved from 0.373171 to 0.574382, and the higher value selected the checkpoint. Raw top probabilities spanned 0.49317–0.50905. NLL was 0.692786 versus 0.693147 for a constant half-probability. **C1b passed** with 0.498575 [0.496731, 0.500152]. Neither control can certify absence of leakage.

Log-odds SD 0.005960. A strictly increasing rescaling preserves ranks. Validation-fitted T = 0.032590 expands these small residual scores. The old initialization screen below used a different, smaller validation subset. Its logits are missing. It cannot provide a causal explanation for this run. [Transcription](../../../results/_screening.json)

| Historical initialization | Validation AUC | Log-odds SD |
| --- | ---: | ---: |
| `seed = 0` | `0.28191` | `0.00987` |
| `seed = 1` | `0.69442` | `0.01500` |
| `seed = 2` | `0.72352` | `0.00491` |
| `seed = 3` | `0.32627` | `0.01335` |
| `seed = 42` | `0.34853` | `0.01798` |

## Dependence on reconstructed mass

On a background subsample the distance correlation of mass with raw signal probability is 0.07574 ± 0.00252 (block jackknife SE). The base-2 Jensen–Shannon divergence is 0.00161. The signal-median cut accepts 81,275 background jets before [histogram limits](../../reviews/score-conventions.md#which-jets-enter-the-mass-histograms) are applied. Restricting to [140, 210] GeV retains 205,417 jets. Within that range R50 is 2.56 and R30 is 4.87. These diagnostics cannot establish decorrelation, independence or physical discovery sensitivity.

## Fixed-weight interventions

C1a used 397,494 retained validation jets. Turning off each addition separately changed raw log loss by Pair -1.134e-06, S→V -1.565e-05, V→S -4.336e-05 nats per jet. Positive changes mean worse predictions. Removing all three changed 41,706 class decisions. At the same zero logit-difference cut the edited network predicted class one on 360,621 of 397,494 jets, with AUC 0.584487.

[Interpretation and controls](../../reviews/ablations.md) · [All validation contrasts](../../../results/ablations/C1a.json)

## Example outputs

| Row | Target | Prediction | Raw P(class 1) | pT (GeV) | Mass (GeV) | N | Shown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | Top | 0.5022 | 604.31 | 73.59 | 17 | 17 |
| 30 | Top | Top | 0.5049 | 551.76 | 165.97 | 38 | 38 |
| 1 | QCD | Top | 0.5014 | 564.02 | 113.15 | 61 | 40 |
| 31 | Top | Top | 0.5010 | 636.02 | 179.94 | 45 | 40 |
| 2 | QCD | QCD | 0.5000 | 646.01 | 71.6 | 45 | 40 |
| 32 | Top | Top | 0.5003 | 646.02 | 175.64 | 51 | 40 |
| 3 | QCD | Top | 0.5007 | 577.56 | 150.7 | 74 | 40 |
| 33 | Top | Top | 0.5023 | 566.76 | 170.22 | 41 | 40 |

Class-balanced lowest indices. Scores are rounded. For C1b the target identifies the original row, not the source class.

[Learnings](learnings.md) · [Original report, superseded interpretation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05009f576a76329119a3a9cc2b0f3570338/reports/experiments/t1_c1a_top_shuffled_s42/experiment.md)
