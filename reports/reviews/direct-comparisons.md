# Which Top scores are better on the same jets?

[Plan before this additional calculation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/acc65d0/reports/reviews/direct-comparisons-plan.md) · [Code](../../src/collider_ml/evaluation/direct.py) · [Intervals](../../results/_direct.json) · [Draws](../../results/_direct_draws.npz) · [Reproduction](../../docs/reproducibility.md#reproduce-the-direct-top-comparisons)

## Interpretation

These comparisons reuse known results. They add missing paired uncertainty estimates for the [original fitted models](../experiments/experiments.md). The design changed after looking at previous test results. A favorable direction here cannot establish the registered effect over independent training seeds. The [early screening models](../experiments/t1_stage1_screening/experiment.md), [training-label and input controls](independent-review.md), [separate quark–gluon comparison](qg-comparison.md) and [literature estimates](../state-of-the-art-review.md) answer different questions.

**What differs.** B1 uses the architecture of [Petitjean et al.](https://arxiv.org/abs/2512.17011) at standard width. B2 widens the scalar channels in our local fit. Our M2v3 extension shares the regularized training recipe with these baselines. Our earlier M2v2 changed several other choices. Our C2 adaptation of [Komiske et al.](https://arxiv.org/abs/1810.05165) also changes inputs, size and training budget. The [run matrix](../runs.md) covers training and restart details. Training time includes different interruptions and host loads. No throughput benchmark was run.

**What is paired.** The [frozen arrays](../../results/frozen/manifest.json) provide two logits and one binary label in identical test-row order. For each panel we draw with replacement within each class, preserving both class sizes. The same seed, ordered row indices and labels supply identical bootstrap samples to all five classifiers. We subtract scores within each replicate before computing the percentile limits. This preserves covariance between the two classifiers. See [R pROC](https://search.r-project.org/CRAN/refmans/pROC/help/pROC-package.html), [paired percentile resampling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) and the [implementation](../../src/collider_ml/evaluation/evidence.py). All original marginal and paired summaries for these scores are checked. The [larger simulation](precision.md) saved paired rejection differences only. Within each common draw, subtract the M2v3 minus M2v2 contrast from M2v3 minus baseline to recover M2v2 minus baseline. C2 was outside that simulation.

**What is fixed.** Temperature scaling (T) uses the original validation fit for full samples and the existing refit on retained validation for filtered samples. Each bootstrap conditions on that value. Filtered results remove test inputs with an earlier split match and keep the first remaining copy. The full panel treats repeated jets as separate rows. Filtering cannot recover an untouched test set or eliminate unobserved event correlations. These pointwise ranges do not give simultaneous coverage over endpoints, fitted networks, or data choices. No p-values or multiple-testing decisions follow. See the [overlap audit](../../results/_split_audit.json) and [hypothesis assessment](independent-review.md).

**What calibration means.** Accuracy, ROC AUC, log loss (NLL) and rejection (R50, R30) use the [existing definitions](../standardized-methods-review.md). Binary Brier score averages squared probability error. For binned confidence error (ECE) the [same bins](../../src/collider_ml/evaluation/evidence.py) and [same decision rule](../../tests/test_direct.py) are applied on every draw. If $w_i$ is the number of copies of jet $i$, confidence $c_i$ is the larger class probability and $a_i$ indicates a correct classification, then

$$
\mathrm{ECE}^*=\frac{1}{\sum_i w_i}\sum_{b}\left|\sum_{i:c_i\in b}w_i(a_i-c_i)\right|.
$$

The absolute value acts after summation in each bin. Estimated ECE can be biased even when predicted probabilities are well calibrated. The displayed ECE ranges quantify spread of this binned statistic, with no inference about the sign of a population calibration change. See [Guo et al.](https://proceedings.mlr.press/v70/guo17a.html) and [Roelofs et al.](https://proceedings.mlr.press/v151/roelofs22a.html).

## Results

<!-- BEGIN tables -->
**Bold means the better observed value.** The arrows tell you which way is better. Differences always subtract the right model from the left. Accuracy differences use percentage points (pp). The final column asks whether a pointwise interval excludes zero. The first range uses 2,000 paired bootstrap resamples within each class. For rejection the second line, where available, uses 100,000 draws on the same panel. Both condition on fixed weights and temperatures. An unresolved comparison can still have a better point estimate. The ECE ranges show resampling spread only. Time is elapsed training time.

### M2v3 (ours) against B2 (prior, widened here)

**Full test · 404,000 jets.**

| Metric | M2v3 (ours) | B2 (prior, widened here) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.295%** | 94.168% | +0.127 pp | [+0.087 pp, +0.166 pp] | M2v3 (ours) |
| AUC ↑ | **0.987298** | 0.986720 | +0.000578 | [+0.000506, +0.000648] | M2v3 (ours) |
| NLL ↓ | **0.142859** | 0.145948 | -0.003089 | [-0.003481, -0.002686] | M2v3 (ours) |
| NLL(T) ↓ | **0.141886** | 0.144969 | -0.003083 | [-0.003430, -0.002721] | M2v3 (ours) |
| R50 ↑ | **573.62** | 531.35 | +42.27 | [+0.00, +84.35]<br>100,000 draws [+3.01, +84.67] | Unresolved<br>M2v3 (ours) |
| R30 ↑ | **2347.84** | 2294.48 | +53.36 | [-335.91, +506.96]<br>100,000 draws [-336.96, +496.02] | Unresolved<br>Unresolved |
| Brier ↓ | **0.042175** | 0.043110 | -0.000934 | [-0.001071, -0.000803] | M2v3 (ours) |
| ECE ↓ | 0.007588 | **0.007426** | +0.000162 | [-0.000229, +0.000551] | Descriptive |
| ECE(T) ↓ | 0.001435 | **0.001386** | +0.000049 | [-0.000522, +0.000719] | Descriptive |
| Time ↓ | 6.573 h | **4.589 h** | +1.984 h | — | Descriptive |

**Filtered test · 396,909 jets.**

| Metric | M2v3 (ours) | B2 (prior, widened here) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.290%** | 94.166% | +0.124 pp | [+0.085 pp, +0.161 pp] | M2v3 (ours) |
| AUC ↑ | **0.987294** | 0.986724 | +0.000569 | [+0.000495, +0.000640] | M2v3 (ours) |
| NLL ↓ | **0.142878** | 0.145928 | -0.003050 | [-0.003439, -0.002643] | M2v3 (ours) |
| NLL(T) ↓ | **0.141903** | 0.144951 | -0.003048 | [-0.003388, -0.002686] | M2v3 (ours) |
| R50 ↑ | **573.36** | 531.86 | +41.50 | [+2.62, +83.75]<br>100,000 draws [+1.47, +84.06] | M2v3 (ours)<br>M2v3 (ours) |
| R30 ↑ | **2390.17** | 2306.79 | +83.38 | [-315.84, +556.64]<br>100,000 draws [-314.34, +546.99] | Unresolved<br>Unresolved |
| Brier ↓ | **0.042188** | 0.043116 | -0.000928 | [-0.001057, -0.000793] | M2v3 (ours) |
| ECE ↓ | 0.007653 | **0.007451** | +0.000202 | [-0.000175, +0.000570] | Descriptive |
| ECE(T) ↓ | 0.001487 | **0.001454** | +0.000033 | [-0.000594, +0.000731] | Descriptive |

### M2v3 (ours) against B1 (prior)

**Full test · 404,000 jets.**

| Metric | M2v3 (ours) | B1 (prior) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.295%** | 94.177% | +0.118 pp | [+0.079 pp, +0.160 pp] | M2v3 (ours) |
| AUC ↑ | **0.987298** | 0.986817 | +0.000481 | [+0.000409, +0.000553] | M2v3 (ours) |
| NLL ↓ | **0.142859** | 0.145382 | -0.002523 | [-0.002927, -0.002137] | M2v3 (ours) |
| NLL(T) ↓ | **0.141886** | 0.144473 | -0.002587 | [-0.002941, -0.002238] | M2v3 (ours) |
| R50 ↑ | **573.62** | 537.01 | +36.61 | [-10.47, +81.40]<br>100,000 draws [-8.43, +80.47] | Unresolved<br>Unresolved |
| R30 ↑ | **2347.84** | 2148.02 | +199.82 | [-165.47, +665.65]<br>100,000 draws [-172.83, +672.74] | Unresolved<br>Unresolved |
| Brier ↓ | **0.042175** | 0.042977 | -0.000801 | [-0.000929, -0.000669] | M2v3 (ours) |
| ECE ↓ | 0.007588 | **0.007067** | +0.000521 | [+0.000109, +0.000891] | Descriptive |
| ECE(T) ↓ | 0.001435 | **0.001165** | +0.000269 | [-0.000389, +0.000864] | Descriptive |
| Time ↓ | 6.573 h | **4.426 h** | +2.147 h | — | Descriptive |

**Filtered test · 396,909 jets.**

| Metric | M2v3 (ours) | B1 (prior) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.290%** | 94.172% | +0.118 pp | [+0.081 pp, +0.156 pp] | M2v3 (ours) |
| AUC ↑ | **0.987294** | 0.986818 | +0.000476 | [+0.000405, +0.000548] | M2v3 (ours) |
| NLL ↓ | **0.142878** | 0.145385 | -0.002507 | [-0.002913, -0.002123] | M2v3 (ours) |
| NLL(T) ↓ | **0.141903** | 0.144476 | -0.002573 | [-0.002931, -0.002231] | M2v3 (ours) |
| R50 ↑ | **573.36** | 537.63 | +35.74 | [-5.99, +80.00]<br>100,000 draws [-8.41, +80.44] | Unresolved<br>Unresolved |
| R30 ↑ | **2390.17** | 2180.04 | +210.12 | [-186.35, +713.23]<br>100,000 draws [-183.83, +708.95] | Unresolved<br>Unresolved |
| Brier ↓ | **0.042188** | 0.042987 | -0.000799 | [-0.000931, -0.000673] | M2v3 (ours) |
| ECE ↓ | 0.007653 | **0.007123** | +0.000530 | [+0.000165, +0.000890] | Descriptive |
| ECE(T) ↓ | 0.001487 | **0.001227** | +0.000260 | [-0.000396, +0.000864] | Descriptive |

### M2v3 (ours) against C2 (prior, adapted here)

**Full test · 404,000 jets.**

| Metric | M2v3 (ours) | C2 (prior, adapted here) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.295%** | 91.698% | +2.597 pp | [+2.526 pp, +2.672 pp] | M2v3 (ours) |
| AUC ↑ | **0.987298** | 0.971725 | +0.015573 | [+0.015255, +0.015904] | M2v3 (ours) |
| NLL ↓ | **0.142859** | 0.204104 | -0.061244 | [-0.062341, -0.060123] | M2v3 (ours) |
| NLL(T) ↓ | **0.141886** | 0.204073 | -0.062187 | [-0.063213, -0.061135] | M2v3 (ours) |
| R50 ↑ | **573.62** | 94.80 | +478.82 | [+421.60, +543.73] | M2v3 (ours) |
| R30 ↑ | **2347.84** | 302.72 | +2045.12 | [+1640.82, +2671.96] | M2v3 (ours) |
| Brier ↓ | **0.042175** | 0.061356 | -0.019180 | [-0.019527, -0.018816] | M2v3 (ours) |
| ECE ↓ | 0.007588 | **0.001463** | +0.006125 | [+0.005205, +0.006512] | Descriptive |
| ECE(T) ↓ | 0.001435 | **0.001336** | +0.000099 | [-0.000828, +0.000887] | Descriptive |
| Time ↓ | 6.573 h | **0.193 h** | +6.380 h | — | Descriptive |

**Filtered test · 396,909 jets.**

| Metric | M2v3 (ours) | C2 (prior, adapted here) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.290%** | 91.695% | +2.595 pp | [+2.519 pp, +2.667 pp] | M2v3 (ours) |
| AUC ↑ | **0.987294** | 0.971697 | +0.015596 | [+0.015260, +0.015925] | M2v3 (ours) |
| NLL ↓ | **0.142878** | 0.204172 | -0.061294 | [-0.062457, -0.060103] | M2v3 (ours) |
| NLL(T) ↓ | **0.141903** | 0.204140 | -0.062237 | [-0.063347, -0.061151] | M2v3 (ours) |
| R50 ↑ | **573.36** | 94.51 | +478.85 | [+422.11, +540.61] | M2v3 (ours) |
| R30 ↑ | **2390.17** | 301.50 | +2088.67 | [+1677.16, +2735.25] | M2v3 (ours) |
| Brier ↓ | **0.042188** | 0.061376 | -0.019188 | [-0.019570, -0.018800] | M2v3 (ours) |
| ECE ↓ | 0.007653 | **0.001437** | +0.006216 | [+0.005252, +0.006614] | Descriptive |
| ECE(T) ↓ | 0.001487 | **0.001306** | +0.000181 | [-0.000742, +0.000918] | Descriptive |

### M2v3 (ours) against M2v2 (ours, earlier)

**Full test · 404,000 jets.**

| Metric | M2v3 (ours) | M2v2 (ours, earlier) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.295%** | 94.197% | +0.099 pp | [+0.060 pp, +0.138 pp] | M2v3 (ours) |
| AUC ↑ | **0.987298** | 0.986742 | +0.000556 | [+0.000476, +0.000636] | M2v3 (ours) |
| NLL ↓ | **0.142859** | 0.146988 | -0.004129 | [-0.004612, -0.003664] | M2v3 (ours) |
| NLL(T) ↓ | **0.141886** | 0.145119 | -0.003233 | [-0.003640, -0.002826] | M2v3 (ours) |
| R50 ↑ | **573.62** | 487.71 | +85.90 | [+40.28, +129.32]<br>100,000 draws [+40.72, +131.44] | M2v3 (ours)<br>M2v3 (ours) |
| R30 ↑ | **2347.84** | 1999.15 | +348.69 | [-32.23, +823.72]<br>100,000 draws [-27.62, +824.06] | Unresolved<br>Unresolved |
| Brier ↓ | **0.042175** | 0.042995 | -0.000819 | [-0.000956, -0.000679] | M2v3 (ours) |
| ECE ↓ | **0.007588** | 0.007747 | -0.000159 | [-0.000602, +0.000172] | Descriptive |
| ECE(T) ↓ | **0.001435** | 0.002549 | -0.001114 | [-0.001951, +0.000073] | Descriptive |
| Time ↓ | 6.573 h | **6.115 h** | +0.457 h | — | Descriptive |

**Filtered test · 396,909 jets.**

| Metric | M2v3 (ours) | M2v2 (ours, earlier) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.290%** | 94.189% | +0.101 pp | [+0.061 pp, +0.140 pp] | M2v3 (ours) |
| AUC ↑ | **0.987294** | 0.986719 | +0.000575 | [+0.000501, +0.000658] | M2v3 (ours) |
| NLL ↓ | **0.142878** | 0.147123 | -0.004245 | [-0.004731, -0.003798] | M2v3 (ours) |
| NLL(T) ↓ | **0.141903** | 0.145238 | -0.003335 | [-0.003750, -0.002950] | M2v3 (ours) |
| R50 ↑ | **573.36** | 485.05 | +88.32 | [+44.25, +129.66]<br>100,000 draws [+43.00, +133.58] | M2v3 (ours)<br>M2v3 (ours) |
| R30 ↑ | **2390.17** | 1983.84 | +406.33 | [+37.36, +893.12]<br>100,000 draws [+25.91, +895.71] | M2v3 (ours)<br>M2v3 (ours) |
| Brier ↓ | **0.042188** | 0.043039 | -0.000850 | [-0.000996, -0.000714] | M2v3 (ours) |
| ECE ↓ | **0.007653** | 0.007851 | -0.000198 | [-0.000630, +0.000147] | Descriptive |
| ECE(T) ↓ | **0.001487** | 0.002533 | -0.001046 | [-0.001886, +0.000055] | Descriptive |

### M2v2 (ours, earlier) against B2 (prior, widened here)

**Full test · 404,000 jets.**

| Metric | M2v2 (ours, earlier) | B2 (prior, widened here) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.197%** | 94.168% | +0.028 pp | [-0.015 pp, +0.071 pp] | Unresolved |
| AUC ↑ | **0.986742** | 0.986720 | +0.000022 | [-0.000064, +0.000104] | Unresolved |
| NLL ↓ | 0.146988 | **0.145948** | +0.001040 | [+0.000526, +0.001552] | B2 (prior, widened here) |
| NLL(T) ↓ | 0.145119 | **0.144969** | +0.000150 | [-0.000291, +0.000589] | Unresolved |
| R50 ↑ | 487.71 | **531.35** | -43.64 | [-86.36, +1.30]<br>100,000 draws [-86.43, +1.39] | Unresolved<br>Unresolved |
| R30 ↑ | 1999.15 | **2294.48** | -295.33 | [-701.59, +56.61]<br>100,000 draws [-700.63, +58.81] | Unresolved<br>Unresolved |
| Brier ↓ | **0.042995** | 0.043110 | -0.000115 | [-0.000270, +0.000042] | Unresolved |
| ECE ↓ | 0.007747 | **0.007426** | +0.000321 | [-0.000052, +0.000791] | Descriptive |
| ECE(T) ↓ | 0.002549 | **0.001386** | +0.001162 | [+0.000118, +0.001985] | Descriptive |
| Time ↓ | 6.115 h | **4.589 h** | +1.527 h | — | Descriptive |

**Filtered test · 396,909 jets.**

| Metric | M2v2 (ours, earlier) | B2 (prior, widened here) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.189%** | 94.166% | +0.023 pp | [-0.020 pp, +0.066 pp] | Unresolved |
| AUC ↑ | 0.986719 | **0.986724** | -0.000005 | [-0.000093, +0.000077] | Unresolved |
| NLL ↓ | 0.147123 | **0.145928** | +0.001195 | [+0.000700, +0.001696] | B2 (prior, widened here) |
| NLL(T) ↓ | 0.145238 | **0.144951** | +0.000286 | [-0.000132, +0.000715] | Unresolved |
| R50 ↑ | 485.05 | **531.86** | -46.81 | [-90.22, +0.00]<br>100,000 draws [-89.46, -1.38] | Unresolved<br>B2 (prior, widened here) |
| R30 ↑ | 1983.84 | **2306.79** | -322.95 | [-727.79, +19.29]<br>100,000 draws [-727.64, +26.51] | Unresolved<br>Unresolved |
| Brier ↓ | **0.043039** | 0.043116 | -0.000077 | [-0.000219, +0.000070] | Unresolved |
| ECE ↓ | 0.007851 | **0.007451** | +0.000401 | [-3.74e-07, +0.000862] | Descriptive |
| ECE(T) ↓ | 0.002533 | **0.001454** | +0.001079 | [+0.000054, +0.001962] | Descriptive |

### M2v2 (ours, earlier) against B1 (prior)

**Full test · 404,000 jets.**

| Metric | M2v2 (ours, earlier) | B1 (prior) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.197%** | 94.177% | +0.020 pp | [-0.021 pp, +0.060 pp] | Unresolved |
| AUC ↑ | 0.986742 | **0.986817** | -0.000075 | [-0.000156, +0.000013] | Unresolved |
| NLL ↓ | 0.146988 | **0.145382** | +0.001606 | [+0.001103, +0.002101] | B1 (prior) |
| NLL(T) ↓ | 0.145119 | **0.144473** | +0.000646 | [+0.000202, +0.001064] | B1 (prior) |
| R50 ↑ | 487.71 | **537.01** | -49.29 | [-94.63, -5.10]<br>100,000 draws [-95.16, -5.51] | B1 (prior)<br>B1 (prior) |
| R30 ↑ | 1999.15 | **2148.02** | -148.87 | [-495.69, +202.46]<br>100,000 draws [-507.05, +206.54] | Unresolved<br>Unresolved |
| Brier ↓ | 0.042995 | **0.042977** | +0.000018 | [-0.000130, +0.000172] | Unresolved |
| ECE ↓ | 0.007747 | **0.007067** | +0.000680 | [+0.000300, +0.001123] | Descriptive |
| ECE(T) ↓ | 0.002549 | **0.001165** | +0.001383 | [+0.000285, +0.002062] | Descriptive |
| Time ↓ | 6.115 h | **4.426 h** | +1.690 h | — | Descriptive |

**Filtered test · 396,909 jets.**

| Metric | M2v2 (ours, earlier) | B1 (prior) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.189%** | 94.172% | +0.017 pp | [-0.026 pp, +0.057 pp] | Unresolved |
| AUC ↑ | 0.986719 | **0.986818** | -0.000099 | [-0.000183, -0.000016] | B1 (prior) |
| NLL ↓ | 0.147123 | **0.145385** | +0.001738 | [+0.001215, +0.002249] | B1 (prior) |
| NLL(T) ↓ | 0.145238 | **0.144476** | +0.000762 | [+0.000332, +0.001206] | B1 (prior) |
| R50 ↑ | 485.05 | **537.63** | -52.58 | [-95.12, -7.34]<br>100,000 draws [-96.79, -7.05] | B1 (prior)<br>B1 (prior) |
| R30 ↑ | 1983.84 | **2180.04** | -196.20 | [-570.40, +165.34]<br>100,000 draws [-565.12, +160.71] | Unresolved<br>Unresolved |
| Brier ↓ | 0.043039 | **0.042987** | +0.000052 | [-0.000103, +0.000200] | Unresolved |
| ECE ↓ | 0.007851 | **0.007123** | +0.000729 | [+0.000342, +0.001149] | Descriptive |
| ECE(T) ↓ | 0.002533 | **0.001227** | +0.001306 | [+0.000266, +0.002057] | Descriptive |

### M2v2 (ours, earlier) against C2 (prior, adapted here)

**Full test · 404,000 jets.**

| Metric | M2v2 (ours, earlier) | C2 (prior, adapted here) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.197%** | 91.698% | +2.499 pp | [+2.430 pp, +2.574 pp] | M2v2 (ours, earlier) |
| AUC ↑ | **0.986742** | 0.971725 | +0.015017 | [+0.014703, +0.015345] | M2v2 (ours, earlier) |
| NLL ↓ | **0.146988** | 0.204104 | -0.057116 | [-0.058285, -0.055989] | M2v2 (ours, earlier) |
| NLL(T) ↓ | **0.145119** | 0.204073 | -0.058954 | [-0.060010, -0.057915] | M2v2 (ours, earlier) |
| R50 ↑ | **487.71** | 94.80 | +392.92 | [+351.37, +448.69] | M2v2 (ours, earlier) |
| R30 ↑ | **1999.15** | 302.72 | +1696.43 | [+1358.42, +2154.62] | M2v2 (ours, earlier) |
| Brier ↓ | **0.042995** | 0.061356 | -0.018361 | [-0.018719, -0.018008] | M2v2 (ours, earlier) |
| ECE ↓ | 0.007747 | **0.001463** | +0.006284 | [+0.005416, +0.006721] | Descriptive |
| ECE(T) ↓ | 0.002549 | **0.001336** | +0.001213 | [+0.000200, +0.001752] | Descriptive |
| Time ↓ | 6.115 h | **0.193 h** | +5.922 h | — | Descriptive |

**Filtered test · 396,909 jets.**

| Metric | M2v2 (ours, earlier) | C2 (prior, adapted here) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.189%** | 91.695% | +2.494 pp | [+2.416 pp, +2.571 pp] | M2v2 (ours, earlier) |
| AUC ↑ | **0.986719** | 0.971697 | +0.015022 | [+0.014684, +0.015352] | M2v2 (ours, earlier) |
| NLL ↓ | **0.147123** | 0.204172 | -0.057049 | [-0.058217, -0.055841] | M2v2 (ours, earlier) |
| NLL(T) ↓ | **0.145238** | 0.204140 | -0.058902 | [-0.059980, -0.057800] | M2v2 (ours, earlier) |
| R50 ↑ | **485.05** | 94.51 | +390.53 | [+349.18, +443.47] | M2v2 (ours, earlier) |
| R30 ↑ | **1983.84** | 301.50 | +1682.34 | [+1346.58, +2157.79] | M2v2 (ours, earlier) |
| Brier ↓ | **0.043039** | 0.061376 | -0.018338 | [-0.018714, -0.017946] | M2v2 (ours, earlier) |
| ECE ↓ | 0.007851 | **0.001437** | +0.006414 | [+0.005455, +0.006834] | Descriptive |
| ECE(T) ↓ | 0.002533 | **0.001306** | +0.001227 | [+0.000212, +0.001851] | Descriptive |
<!-- END tables -->
