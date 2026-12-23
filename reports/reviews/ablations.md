# What changes when a component is turned off?

**Post hoc validation analysis of fixed models.** The original hypotheses require new training runs. This analysis checks a different claim about the software and the released weights. We keep the original jets, disable part of the computation and observe how the predictions change. The strongest conclusion concerns the particular edited function on the evaluated sample. No result here changes the [registered decisions](independent-review.md#3-decisions-under-the-original-hypotheses).

[Plan fixed before intervening](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/8acf1ab/reports/reviews/ablation-plan.md) · [Inference](../../scripts/audit_ablation.py) · [Interventions and estimators](../../src/collider_ml/evaluation/ablation.py) · [Independent checks](../../tests/test_fixed_ablation.py) · [Reproduce](../../docs/reproducibility.md#fixed-weight-interventions)

## What is compared?

In all blocks of each eligible [extended classifier](../../src/collider_ml/models/coupled_slim.py), we multiply a particular additive term by zero for removal or by one half for a sensitivity check. We follow the idea of [masking components during inference](https://arxiv.org/pdf/1905.10650). The following edits address different terms of the [forward calculation](../../docs/architecture.md).

- **Pair** multiplies the extra rest-frame bias in the attention logits. Disabling it leaves the original self-attention, normalization and padding mask.
- **S→V** changes the projection of scalars into the vector gate. The original vector inner product remains.
- **V→S** changes the projection of a compressed vector inner product into the scalar output. It does not remove all ways the scalars can depend on vectors.

We apply the edits to M2v3 and M2v2 on Top, to the failed C1a training-label control on Top and to the M4a fit on QG. The classifier receives no labels or row indices. We require both original logits to match on every validation row, then apply the same [exclusion mask](../../results/_split_audit.json) to each condition. This mask removes training matches and later copies within validation. Earlier selection on validation limits the analysis. There is no held-out test intervention.

## Why include last-block controls?

The classifier reads the final scalar value at the global token. In the final attention layer its query sees a row of zeros in the additive pair bias. Changing the gate on that bias can affect other queries. The subsequent operations in the last block and the output map are token-wise. They give those queries no further opportunity to influence the global token. Thus the last pair gate has no directed path to the output, even though its parameter tensor is marked trainable. This statement concerns the global-token architecture with finite values.

Likewise the final scalar-to-vector projection affects only the discarded last vector update. The vector-to-scalar term uses the original invariant inner product before the first projection is added. Replacing just the final scalar-to-vector matrix with a rectangular identity should leave the logits unchanged. We test both controls separately, require the parameter values to change and check restoration against the original state. A separate [synthetic test](../../tests/test_fixed_ablation.py) compares edited parameters to scaling the contributions at module outputs. It also checks [CUDA graph replay](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs) after capture.

## Results and limitations

<!-- BEGIN measurements -->
Validation-only interventions cover 4 of 4 eligible classifiers. M2v3 used 397,494 retained validation jets. Turning off each addition separately changed raw log loss by Pair +0.684683, S→V +0.000666, V→S +0.861490 nats per jet. Positive changes mean worse predictions. Removing all three changed 203,780 class decisions. At the same zero logit-difference cut the edited network predicted class one on 0 of 397,494 jets, with AUC 0.900184. Pair is the additive attention bias. S→V and V→S are the extra scalar-to-vector and vector-to-scalar projections. These changes test reliance by fitted networks. Training with the component absent could give different results.

![Effect of removing or halving each added term on raw validation loss](../../assets/figures/ablation.png)

**Additional descriptive check after seeing M2v3.** We decomposed every condition's existing decisions at the original threshold into true negatives (TN), false positives (FP), false negatives (FN) and true positives (TP). Exact ties count as positive. We independently check the rank sum against AUC and the confusion matrix against accuracy. The three score summaries are logit differences for class one minus class zero. AUC depends on order. If even the largest difference is below zero, every prediction is negative at this cut, regardless of how well the scores rank jets. No threshold was refitted. [Decision thresholds](https://scikit-learn.org/stable/modules/classification_threshold.html) · [Calculation](../../src/collider_ml/evaluation/ablation_cuts.py)

Brackets give approximate pointwise 95% intervals. For the last pair control and last S→V identity, both logits must match before exclusions as well. Half means half strength with the other paths present. All other edited terms are removed. A positive interaction means a positive finite difference of losses as defined in the [protocol](ablation-plan.md).

### M2v3 · Top

[All validation logits](../../results/ablations/M2v3.npz) · [Measured statistics](../../results/ablations/M2v3.json) · [Pinned weights](https://huggingface.co/BurnyCoder/collider-ml-t1-m2-c3-top-muon-reg-s42/tree/50ff716245c74afaee910b6bd6b7e32c40c1f047)

Retained 397,494 of 403,000 validation jets, with 198,766 class zero and 198,728 class one. The intact classifier and both last-block checks matched both logits on every original row. All statistics below use only the retained rows.

| Edit | NLL | Δ NLL [95% CI] | AUC | Accuracy | Corrected | Introduced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intact | 0.1456507 | +0 [+0, +0] | 0.986769 | 94.1815% | 0 | 0 |
| Final pair gate only | 0.1456507 | +0 [+0, +0] | 0.986769 | 94.1815% | 0 | 0 |
| Final S→V identity | 0.1456507 | +0 [+0, +0] | 0.986769 | 94.1815% | 0 | 0 |
| Pair | 0.8303337 | +0.684683 [+0.681911, +0.687455] | 0.950823 | 62.5368% | 12,946 | 138,732 |
| S→V | 0.1463164 | +0.000666 [+0.000485, +0.000846] | 0.986648 | 94.1509% | 1,403 | 1,525 |
| V→S | 1.0071411 | +0.861490 [+0.859409, +0.863572] | 0.960507 | 51.9062% | 14,073 | 182,115 |
| Pair + S→V | 0.9684372 | +0.822786 [+0.819791, +0.825782] | 0.947660 | 58.8686% | 13,181 | 153,548 |
| Pair + V→S | 1.9768621 | +1.831211 [+1.828875, +1.833548] | 0.905243 | 50.0048% | 14,090 | 189,690 |
| S→V + V→S | 1.1132300 | +0.967579 [+0.965387, +0.969772] | 0.957654 | 51.3859% | 14,075 | 184,185 |
| Pair + S→V + V→S | 2.2012133 | +2.055563 [+2.053105, +2.058020] | 0.900184 | 50.0048% | 14,090 | 189,690 |
| Half Pair | 0.2906488 | +0.144998 [+0.143330, +0.146666] | 0.974060 | 87.7498% | 9,634 | 35,200 |
| Half S→V | 0.1457135 | +6.283e-05 [-1.545e-05, +0.000141] | 0.986750 | 94.1735% | 615 | 647 |
| Half V→S | 0.2020769 | +0.056426 [+0.055391, +0.057461] | 0.984377 | 91.4152% | 8,341 | 19,337 |

Corrected and introduced count mistakes. Exact counts rows where both logits match. The probability columns compare the class-one probability to the intact model. The last column counts changes above the fixed absolute probability threshold.

| Edit | Exact | Class flips | Mean abs. Δp | Max abs. Δp | Above 10⁻⁴ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intact | 397,494 | 0 | 0 | 0 | 0 |
| Final pair gate only | 397,494 | 0 | 0 | 0 | 0 |
| Final S→V identity | 397,494 | 0 | 0 | 0 | 0 |
| Pair | 1 | 151,678 | 0.33627 | 0.997897 | 329,925 |
| S→V | 0 | 2,928 | 0.00857011 | 0.288262 | 268,274 |
| V→S | 0 | 196,188 | 0.406881 | 0.98736 | 325,228 |
| Pair + S→V | 0 | 166,729 | 0.365643 | 0.998303 | 330,568 |
| Pair + V→S | 0 | 203,780 | 0.490183 | 0.999372 | 339,075 |
| S→V + V→S | 0 | 198,260 | 0.422267 | 0.991398 | 326,182 |
| Pair + S→V + V→S | 0 | 203,780 | 0.495051 | 0.999501 | 336,774 |
| Half Pair | 1 | 44,834 | 0.122944 | 0.978732 | 329,516 |
| Half S→V | 0 | 1,262 | 0.0036338 | 0.165267 | 238,675 |
| Half V→S | 0 | 27,678 | 0.079248 | 0.860434 | 313,170 |

| Edit | TN | FP | FN | TP | Ties | Min | Median | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Intact | 184,676 | 14,090 | 9,038 | 189,690 | 0 | -11.663 | +0.39289 | +10.066 |
| Final pair gate only | 184,676 | 14,090 | 9,038 | 189,690 | 0 | -11.663 | +0.39289 | +10.066 |
| Final S→V identity | 184,676 | 14,090 | 9,038 | 189,690 | 0 | -11.663 | +0.39289 | +10.066 |
| Pair | 196,325 | 2,441 | 146,473 | 52,255 | 0 | -11.477 | -3.1085 | +6.7898 |
| S→V | 185,715 | 13,051 | 10,199 | 188,529 | 0 | -11.677 | +0.22058 | +10.07 |
| V→S | 198,735 | 31 | 191,139 | 7,589 | 0 | -10.266 | -3.0779 | +5.1707 |
| Pair + S→V | 196,876 | 1,890 | 161,605 | 37,123 | 0 | -11.578 | -3.476 | +7.0886 |
| Pair + V→S | 198,766 | 0 | 198,728 | 0 | 0 | -10.237 | -4.796 | -1.6468 |
| S→V + V→S | 198,740 | 26 | 193,212 | 5,516 | 0 | -10.675 | -3.354 | +5.3811 |
| Pair + S→V + V→S | 198,766 | 0 | 198,728 | 0 | 0 | -10.464 | -5.3034 | -1.9503 |
| Half Pair | 190,918 | 7,848 | 40,846 | 157,882 | 0 | -11.787 | -1.5446 | +8.8953 |
| Half S→V | 185,098 | 13,668 | 9,492 | 189,236 | 0 | -11.687 | +0.32928 | +10.078 |
| Half V→S | 192,494 | 6,272 | 27,852 | 170,876 | 0 | -11.151 | -1.0472 | +9.2587 |

| Joint removal | Interaction [95% CI] | Standard error |
| --- | ---: | ---: |
| Pair + S→V | +0.137438 [+0.136984, +0.137892] | 0.000231513 |
| Pair + V→S | +0.285038 [+0.282050, +0.288026] | 0.0015246 |
| S→V + V→S | +0.105423 [+0.105108, +0.105739] | 0.000160978 |
| Pair + S→V + V→S | -0.019175 [-0.019690, -0.018661] | 0.000262688 |

For illustration, the first retained validation row of each class. Entries give the uncalibrated probability of class one for the intact model and the named removals.

| Row | Truth | Intact | Pair | S→V | V→S | All three |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 2.32884e-05 | 3.55529e-05 | 1.97893e-05 | 7.37829e-05 | 5.3444e-05 |
| 10 | 1 | 0.985029 | 0.802231 | 0.983437 | 0.166213 | 0.071764 |

Forward passes took 47.51 minutes in total on NVIDIA GeForce RTX 5070 Laptop GPU. Peak PyTorch allocation 0.54 GiB. Maximum sampled reservation 3.27 GiB, maximum sampled system memory use 25.14 GiB. System CPU samples ranged from 18.2% to 27.2%. Local compute, no cloud billing. Durations include batching and transfers and exclude source checks, scoring and publication.

### M2v2 · Top

[All validation logits](../../results/ablations/M2v2.npz) · [Measured statistics](../../results/ablations/M2v2.json) · [Pinned weights](https://huggingface.co/BurnyCoder/collider-ml-t1-m2-c2-top-muon-s42/tree/8c0e563245f4757484773d0bf89c790bd84458be)

Retained 397,494 of 403,000 validation jets, with 198,766 class zero and 198,728 class one. The intact classifier and both last-block checks matched both logits on every original row. All statistics below use only the retained rows.

| Edit | NLL | Δ NLL [95% CI] | AUC | Accuracy | Corrected | Introduced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intact | 0.1498282 | +0 [+0, +0] | 0.986229 | 94.0736% | 0 | 0 |
| Final pair gate only | 0.1498282 | +0 [+0, +0] | 0.986229 | 94.0736% | 0 | 0 |
| Final S→V identity | 0.1498282 | +0 [+0, +0] | 0.986229 | 94.0736% | 0 | 0 |
| Pair | 0.5580849 | +0.408257 [+0.405532, +0.410981] | 0.950766 | 75.2054% | 11,732 | 86,732 |
| S→V | 0.1585988 | +0.008771 [+0.008205, +0.009336] | 0.985213 | 93.6095% | 4,268 | 6,113 |
| V→S | 0.6810575 | +0.531229 [+0.529747, +0.532712] | 0.957105 | 50.1942% | 14,324 | 188,742 |
| Pair + S→V | 0.9300828 | +0.780255 [+0.776178, +0.784331] | 0.947808 | 64.9708% | 12,879 | 128,561 |
| Pair + V→S | 1.5473520 | +1.397524 [+1.394104, +1.400943] | 0.879695 | 50.0048% | 14,326 | 189,497 |
| S→V + V→S | 0.8391629 | +0.689335 [+0.687634, +0.691035] | 0.953726 | 50.0558% | 14,327 | 189,295 |
| Pair + S→V + V→S | 3.3567678 | +3.206940 [+3.201177, +3.212703] | 0.786483 | 50.0048% | 14,326 | 189,497 |
| Half Pair | 0.2361952 | +0.086367 [+0.084847, +0.087887] | 0.973704 | 90.3765% | 7,894 | 22,590 |
| Half S→V | 0.1510834 | +0.001255 [+0.001027, +0.001483] | 0.986038 | 94.0568% | 1,771 | 1,838 |
| Half V→S | 0.1918303 | +0.042002 [+0.041061, +0.042943] | 0.984364 | 91.9699% | 7,545 | 15,907 |

Corrected and introduced count mistakes. Exact counts rows where both logits match. The probability columns compare the class-one probability to the intact model. The last column counts changes above the fixed absolute probability threshold.

| Edit | Exact | Class flips | Mean abs. Δp | Max abs. Δp | Above 10⁻⁴ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intact | 397,494 | 0 | 0 | 0 | 0 |
| Final pair gate only | 397,494 | 0 | 0 | 0 | 0 |
| Final S→V identity | 397,494 | 0 | 0 | 0 | 0 |
| Pair | 1 | 98,464 | 0.235258 | 0.998828 | 340,827 |
| S→V | 0 | 10,381 | 0.0290448 | 0.768357 | 281,927 |
| V→S | 0 | 203,066 | 0.353295 | 0.972319 | 396,063 |
| Pair + S→V | 0 | 141,440 | 0.321386 | 0.999976 | 344,332 |
| Pair + V→S | 0 | 203,823 | 0.461496 | 0.999877 | 382,188 |
| S→V + V→S | 0 | 203,622 | 0.388713 | 0.991083 | 383,594 |
| Pair + S→V + V→S | 0 | 203,823 | 0.50008 | 0.999998 | 366,838 |
| Half Pair | 1 | 30,484 | 0.0828897 | 0.974803 | 327,037 |
| Half S→V | 0 | 3,609 | 0.0101089 | 0.523996 | 253,366 |
| Half V→S | 0 | 23,452 | 0.0741328 | 0.87326 | 324,728 |

| Edit | TN | FP | FN | TP | Ties | Min | Median | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Intact | 184,440 | 14,326 | 9,231 | 189,497 | 0 | -14.239 | +0.35547 | +16.077 |
| Final pair gate only | 184,440 | 14,326 | 9,231 | 189,497 | 0 | -14.239 | +0.35547 | +16.077 |
| Final S→V identity | 184,440 | 14,326 | 9,231 | 189,497 | 0 | -14.239 | +0.35547 | +16.077 |
| Pair | 191,667 | 7,099 | 91,458 | 107,270 | 0 | -13.116 | -2.2033 | +12.378 |
| S→V | 187,985 | 10,781 | 14,621 | 184,107 | 0 | -15.155 | -0.24047 | +15.844 |
| V→S | 198,761 | 5 | 197,970 | 758 | 0 | -10.623 | -1.4543 | +1.296 |
| Pair + S→V | 196,215 | 2,551 | 136,688 | 62,040 | 0 | -15.03 | -3.8679 | +12.02 |
| Pair + V→S | 198,766 | 0 | 198,728 | 0 | 0 | -12.788 | -4.0173 | -0.20007 |
| S→V + V→S | 198,766 | 0 | 198,525 | 203 | 0 | -12.621 | -2.2512 | +0.57192 |
| Pair + S→V + V→S | 198,766 | 0 | 198,728 | 0 | 0 | -15.674 | -7.7789 | -0.64639 |
| Half Pair | 186,412 | 12,354 | 25,899 | 172,829 | 0 | -14.07 | -0.76196 | +15.52 |
| Half S→V | 185,642 | 13,124 | 10,500 | 188,228 | 0 | -14.752 | +0.17882 | +16.128 |
| Half V→S | 191,665 | 7,101 | 24,818 | 173,910 | 0 | -13.078 | -0.64722 | +14.223 |

| Joint removal | Interaction [95% CI] | Standard error |
| --- | ---: | ---: |
| Pair + S→V | +0.363227 [+0.361153, +0.365301] | 0.00105826 |
| Pair + V→S | +0.458038 [+0.455694, +0.460382] | 0.00119584 |
| S→V + V→S | +0.149335 [+0.148618, +0.150051] | 0.00036559 |
| Pair + S→V + V→S | +1.288083 [+1.284681, +1.291485] | 0.00173584 |

For illustration, the first retained validation row of each class. Entries give the uncalibrated probability of class one for the intact model and the named removals.

| Row | Truth | Intact | Pair | S→V | V→S | All three |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 6.36967e-06 | 1.37075e-05 | 1.66538e-06 | 0.000191815 | 1.41412e-05 |
| 10 | 1 | 0.988407 | 0.848647 | 0.982801 | 0.32257 | 0.148301 |

Forward passes took 47.10 minutes in total on NVIDIA GeForce RTX 5070 Laptop GPU. Peak PyTorch allocation 0.54 GiB. Maximum sampled reservation 3.27 GiB, maximum sampled system memory use 25.39 GiB. System CPU samples ranged from 18.6% to 26.9%. Local compute, no cloud billing. Durations include batching and transfers and exclude source checks, scoring and publication.

### C1a · Top

[All validation logits](../../results/ablations/C1a.npz) · [Measured statistics](../../results/ablations/C1a.json) · [Pinned weights](https://huggingface.co/BurnyCoder/collider-ml-t1-c1a-top-shuffled-s42/tree/c583a60c0ce4c74ab37a8d12d21ae510fca43e9e)

Retained 397,494 of 403,000 validation jets, with 198,766 class zero and 198,728 class one. The intact classifier and both last-block checks matched both logits on every original row. All statistics below use only the retained rows.

| Edit | NLL | Δ NLL [95% CI] | AUC | Accuracy | Corrected | Introduced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intact | 0.6927861 | +0 [+0, +0] | 0.573645 | 54.3613% | 0 | 0 |
| Final pair gate only | 0.6927861 | +0 [+0, +0] | 0.573645 | 54.3613% | 0 | 0 |
| Final S→V identity | 0.6927861 | +0 [+0, +0] | 0.573645 | 54.3613% | 0 | 0 |
| Pair | 0.6927850 | -1.134e-06 [-1.518e-06, -7.489e-07] | 0.572908 | 54.4096% | 1,873 | 1,681 |
| S→V | 0.6927705 | -1.565e-05 [-1.74e-05, -1.39e-05] | 0.571573 | 53.9603% | 7,201 | 8,795 |
| V→S | 0.6927428 | -4.336e-05 [-5.159e-05, -3.514e-05] | 0.578809 | 52.4790% | 16,817 | 24,299 |
| Pair + S→V | 0.6927681 | -1.805e-05 [-1.976e-05, -1.634e-05] | 0.571389 | 54.0240% | 6,232 | 7,573 |
| Pair + V→S | 0.6927402 | -4.597e-05 [-5.431e-05, -3.762e-05] | 0.578239 | 52.5361% | 16,962 | 24,217 |
| S→V + V→S | 0.6927539 | -3.227e-05 [-3.948e-05, -2.505e-05] | 0.585007 | 52.1329% | 17,046 | 25,904 |
| Pair + S→V + V→S | 0.6927515 | -3.46e-05 [-4.192e-05, -2.729e-05] | 0.584487 | 52.2083% | 16,574 | 25,132 |
| Half Pair | 0.6927856 | -5.413e-07 [-7.34e-07, -3.486e-07] | 0.573265 | 54.3842% | 941 | 850 |
| Half S→V | 0.6927770 | -9.169e-06 [-1e-05, -8.334e-06] | 0.572751 | 54.1072% | 3,609 | 4,619 |
| Half V→S | 0.6927601 | -2.608e-05 [-3.032e-05, -2.184e-05] | 0.591364 | 52.7902% | 12,861 | 19,106 |

Corrected and introduced count mistakes. Exact counts rows where both logits match. The probability columns compare the class-one probability to the intact model. The last column counts changes above the fixed absolute probability threshold.

| Edit | Exact | Class flips | Mean abs. Δp | Max abs. Δp | Above 10⁻⁴ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intact | 397,494 | 0 | 0 | 0 | 0 |
| Final pair gate only | 397,494 | 0 | 0 | 0 | 0 |
| Final S→V identity | 397,494 | 0 | 0 | 0 | 0 |
| Pair | 1 | 3,554 | 3.49717e-05 | 0.00118502 | 36,866 |
| S→V | 0 | 15,996 | 0.000371958 | 0.00702623 | 356,340 |
| V→S | 0 | 41,116 | 0.00143965 | 0.00434818 | 379,686 |
| Pair + S→V | 0 | 13,805 | 0.000358585 | 0.00705866 | 351,034 |
| Pair + V→S | 0 | 41,179 | 0.00142724 | 0.00436582 | 379,163 |
| S→V + V→S | 0 | 42,950 | 0.00160721 | 0.0093547 | 384,360 |
| Pair + S→V + V→S | 0 | 41,706 | 0.00157822 | 0.00939395 | 383,316 |
| Half Pair | 1 | 1,791 | 1.74088e-05 | 0.000498555 | 9,040 |
| Half S→V | 0 | 8,228 | 0.000175645 | 0.00404446 | 287,315 |
| Half V→S | 0 | 31,967 | 0.000752634 | 0.00224456 | 363,590 |

| Edit | TN | FP | FN | TP | Ties | Min | Median | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Intact | 47,152 | 151,614 | 29,797 | 168,931 | 0 | -0.025907 | +0.0031882 | +0.035531 |
| Final pair gate only | 47,152 | 151,614 | 29,797 | 168,931 | 0 | -0.025907 | +0.0031882 | +0.035531 |
| Final S→V identity | 47,152 | 151,614 | 29,797 | 168,931 | 0 | -0.025907 | +0.0031882 | +0.035531 |
| Pair | 48,510 | 150,256 | 30,963 | 167,765 | 0 | -0.026382 | +0.0031285 | +0.035537 |
| S→V | 39,243 | 159,523 | 23,482 | 175,246 | 0 | -0.025243 | +0.0045168 | +0.034802 |
| V→S | 27,966 | 170,800 | 18,093 | 180,635 | 0 | -0.022595 | +0.010355 | +0.023558 |
| Pair + S→V | 40,475 | 158,291 | 24,461 | 174,267 | 0 | -0.025189 | +0.0044538 | +0.035031 |
| Pair + V→S | 29,007 | 169,759 | 18,907 | 179,821 | 0 | -0.022178 | +0.010227 | +0.023381 |
| S→V + V→S | 21,909 | 176,857 | 13,412 | 185,316 | 0 | -0.020051 | +0.011708 | +0.028752 |
| Pair + S→V + V→S | 22,835 | 175,931 | 14,038 | 184,690 | 0 | -0.020116 | +0.01156 | +0.028752 |
| Half Pair | 47,822 | 150,944 | 30,376 | 168,352 | 0 | -0.025923 | +0.0031593 | +0.035534 |
| Half S→V | 42,940 | 155,826 | 26,595 | 172,133 | 0 | -0.02622 | +0.0037969 | +0.035404 |
| Half V→S | 30,072 | 168,694 | 18,962 | 179,766 | 0 | -0.024145 | +0.0074921 | +0.028364 |

| Joint removal | Interaction [95% CI] | Standard error |
| --- | ---: | ---: |
| Pair + S→V | -1.266e-06 [-1.394e-06, -1.138e-06] | 6.52435e-08 |
| Pair + V→S | -1.47e-06 [-1.709e-06, -1.231e-06] | 1.21941e-07 |
| S→V + V→S | +2.675e-05 [+2.602e-05, +2.748e-05] | 3.73368e-07 |
| Pair + S→V + V→S | +1.534e-06 [+1.462e-06, +1.607e-06] | 3.69626e-08 |

For illustration, the first retained validation row of each class. Entries give the uncalibrated probability of class one for the intact model and the named removals.

| Row | Truth | Intact | Pair | S→V | V→S | All three |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0.501755 | 0.501725 | 0.502461 | 0.501019 | 0.50171 |
| 10 | 1 | 0.501968 | 0.501965 | 0.502378 | 0.50288 | 0.503304 |

Forward passes took 45.29 minutes in total on NVIDIA GeForce RTX 5070 Laptop GPU. Peak PyTorch allocation 0.53 GiB. Maximum sampled reservation 2.39 GiB, maximum sampled system memory use 21.96 GiB. System CPU samples ranged from 17.3% to 29.4%. Local compute, no cloud billing. Durations include batching and transfers and exclude source checks, scoring and publication.

### M4a · QG

[All validation logits](../../results/ablations/M4a.npz) · [Measured statistics](../../results/ablations/M4a.json) · [Pinned weights](https://huggingface.co/BurnyCoder/collider-ml-t1-m4a-qg-exp-muon-reg-s42/tree/bb44f756683371bc8a7bd8c8006e7dfe4fba1bd8)

Retained 200,000 of 200,000 validation jets, with 100,000 class zero and 100,000 class one. The intact classifier and both last-block checks matched both logits on every original row. All statistics below use only the retained rows.

| Edit | NLL | Δ NLL [95% CI] | AUC | Accuracy | Corrected | Introduced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intact | 0.3729189 | +0 [+0, +0] | 0.913598 | 84.2305% | 0 | 0 |
| Final pair gate only | 0.3729189 | +0 [+0, +0] | 0.913598 | 84.2305% | 0 | 0 |
| Final S→V identity | 0.3729189 | +0 [+0, +0] | 0.913598 | 84.2305% | 0 | 0 |
| Pair | 0.5139445 | +0.141026 [+0.138979, +0.143072] | 0.864090 | 75.4995% | 9,453 | 26,915 |
| S→V | 0.3761618 | +0.003243 [+0.002915, +0.003571] | 0.912733 | 84.0705% | 1,738 | 2,058 |
| V→S | 0.4835462 | +0.110627 [+0.109018, +0.112236] | 0.899328 | 77.5430% | 9,609 | 22,984 |
| Pair + S→V | 0.5372950 | +0.164376 [+0.162261, +0.166491] | 0.862035 | 73.9665% | 9,979 | 30,507 |
| Pair + V→S | 0.6225670 | +0.249648 [+0.247356, +0.251940] | 0.843710 | 66.8375% | 11,768 | 46,554 |
| S→V + V→S | 0.5091097 | +0.136191 [+0.134455, +0.137926] | 0.897877 | 76.1125% | 10,208 | 26,444 |
| Pair + S→V + V→S | 0.6431310 | +0.270212 [+0.267870, +0.272554] | 0.841498 | 65.7760% | 12,028 | 48,937 |
| Half Pair | 0.3947313 | +0.021812 [+0.020862, +0.022763] | 0.906932 | 82.9700% | 4,923 | 7,444 |
| Half S→V | 0.3738000 | +0.000881 [+0.000734, +0.001029] | 0.913381 | 84.1740% | 758 | 871 |
| Half V→S | 0.3868737 | +0.013955 [+0.013269, +0.014641] | 0.911030 | 83.4570% | 4,259 | 5,806 |

Corrected and introduced count mistakes. Exact counts rows where both logits match. The probability columns compare the class-one probability to the intact model. The last column counts changes above the fixed absolute probability threshold.

| Edit | Exact | Class flips | Mean abs. Δp | Max abs. Δp | Above 10⁻⁴ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intact | 200,000 | 0 | 0 | 0 | 0 |
| Final pair gate only | 200,000 | 0 | 0 | 0 | 0 |
| Final S→V identity | 200,000 | 0 | 0 | 0 | 0 |
| Pair | 3 | 36,368 | 0.173785 | 0.956033 | 199,864 |
| S→V | 0 | 3,796 | 0.0202376 | 0.295067 | 198,721 |
| V→S | 0 | 32,593 | 0.155745 | 0.741263 | 199,788 |
| Pair + S→V | 0 | 40,486 | 0.188772 | 0.940908 | 199,868 |
| Pair + V→S | 0 | 58,322 | 0.246477 | 0.950277 | 199,909 |
| S→V + V→S | 0 | 36,652 | 0.17221 | 0.77158 | 199,784 |
| Pair + S→V + V→S | 0 | 60,965 | 0.254667 | 0.93743 | 199,913 |
| Half Pair | 3 | 12,367 | 0.0582723 | 0.694379 | 199,409 |
| Half S→V | 0 | 1,629 | 0.00880925 | 0.160321 | 196,676 |
| Half V→S | 0 | 10,065 | 0.0502925 | 0.593921 | 199,339 |

| Edit | TN | FP | FN | TP | Ties | Min | Median | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Intact | 85,895 | 14,105 | 17,434 | 82,566 | 0 | -6.286 | -0.17839 | +4.9966 |
| Final pair gate only | 85,895 | 14,105 | 17,434 | 82,566 | 0 | -6.286 | -0.17839 | +4.9966 |
| Final S→V identity | 85,895 | 14,105 | 17,434 | 82,566 | 0 | -6.286 | -0.17839 | +4.9966 |
| Pair | 91,820 | 8,180 | 40,821 | 59,179 | 0 | -4.6984 | -0.98578 | +3.9136 |
| S→V | 87,168 | 12,832 | 19,027 | 80,973 | 0 | -5.8934 | -0.32388 | +4.874 |
| V→S | 94,940 | 5,060 | 39,854 | 60,146 | 0 | -5.8482 | -1.2115 | +3.9756 |
| Pair + S→V | 93,305 | 6,695 | 45,372 | 54,628 | 0 | -4.3511 | -1.1187 | +3.8125 |
| Pair + V→S | 96,713 | 3,287 | 63,038 | 36,962 | 0 | -5.0021 | -1.2753 | +3.0691 |
| S→V + V→S | 95,642 | 4,358 | 43,417 | 56,583 | 0 | -5.5756 | -1.3774 | +3.9024 |
| Pair + S→V + V→S | 97,183 | 2,817 | 65,631 | 34,369 | 0 | -4.778 | -1.3752 | +3.0616 |
| Half Pair | 88,730 | 11,270 | 22,790 | 77,210 | 0 | -5.9778 | -0.59281 | +4.758 |
| Half S→V | 86,377 | 13,623 | 18,029 | 81,971 | 0 | -6.1327 | -0.23333 | +4.949 |
| Half V→S | 89,432 | 10,568 | 22,518 | 77,482 | 0 | -6.3295 | -0.58833 | +4.7425 |

| Joint removal | Interaction [95% CI] | Standard error |
| --- | ---: | ---: |
| Pair + S→V | +0.020108 [+0.019769, +0.020446] | 0.000172662 |
| Pair + V→S | -0.002005 [-0.003554, -0.000455] | 0.000790586 |
| S→V + V→S | +0.022321 [+0.022059, +0.022582] | 0.000133272 |
| Pair + S→V + V→S | -0.025107 [-0.025402, -0.024812] | 0.000150614 |

For illustration, the first retained validation row of each class. Entries give the uncalibrated probability of class one for the intact model and the named removals.

| Row | Truth | Intact | Pair | S→V | V→S | All three |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0.0401001 | 0.0420611 | 0.0339981 | 0.0358595 | 0.0443247 |
| 2 | 1 | 0.978354 | 0.785646 | 0.975838 | 0.846973 | 0.56207 |

Forward passes took 22.87 minutes in total on NVIDIA GeForce RTX 5070 Laptop GPU. Peak PyTorch allocation 0.54 GiB. Maximum sampled reservation 2.72 GiB, maximum sampled system memory use 23.34 GiB. System CPU samples ranged from 47.2% to 59.8%. Local compute, no cloud billing. Durations include batching and transfers and exclude source checks, scoring and publication.
<!-- END measurements -->

The loss is **uncalibrated** binary negative log likelihood. A positive change means that applying the edit made the average prediction worse by that many nats per retained jet. A changed class can correct or introduce a mistake. AUC measures rank order and can change even when probabilities hardly move. The [plan](ablation-plan.md) defines accuracy, the probability threshold, finite differences and conditional intervals. Each two-way contrast subtracts the two individual effects from the change after removing both paths. The three-way contrast subtracts all three individual effects and all three two-way contrasts from the change after removing all paths. These measure nonadditivity on the loss scale. They cannot uniquely identify a physical mechanism or a training interaction.

All intervals are approximate pointwise normal intervals for paired changes conditional on the fitted models and observed class counts. We estimate the variance from within-class differences. The calculation assumes independent jets within each class. Exact zero variance can result from identical outputs. It is not a confidence guarantee. These intervals omit dependence between events, model training and selection. There is no multiplicity correction or formal test here.

The intervened network can visit internal states that were unusual during fitting. See [Hase, Xie and Bansal](https://arxiv.org/abs/2106.00786) for the corresponding issue in input feature removal and [Zhang and Nanda](https://arxiv.org/abs/2309.16042) for sensitivity to the chosen metric in language models. We use these as cautions across settings. Even a very large loss increase after removal would not establish a gain from training with the component. An appropriate training comparison would refit each arm under matched budgets, preprocessing and seed replication. [Design requirements](../plan.md)
