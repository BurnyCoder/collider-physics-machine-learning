# Performance on repeated Top inputs

Post hoc [plan](overlap-loss-plan.md) [published before these calculations](https://github.com/BurnyCoder/collider-physics-machine-learning/commit/cd2b84b). Overall results, filtered scores, validation selection and control histories were already known. [Frozen output](../../results/_overlap_loss.json) · [Source groups](top-source-overlap.md) · [Validation control design](validation-control-protocol.md)

M2v3 minus B2 log loss was -0.0030892 nats per jet overall and -0.0030596 after removing 4,727 training matches and restoring the original class proportions. This small change measures the direct contribution of these test rows. It cannot estimate a retraining effect. Separately, among 372 validation inputs shared with training, the assigned-label slope at the fixed endpoint was -0.002328 percentage points on 69 consumed matches versus +0.000750 on 303 unused ones. Omitting one fit at a time gives -0.003714 to +0.000069 for consumed matches. These results do not establish memorization or rule out leakage.

## Test rows shared with training

We compare matches on the full unordered constituent set with all other test rows. The second group can still contain validation matches and within-test repeats. This is a different question from removing [all identified overlaps](top-source-overlap.md). Matching inputs may differ systematically in difficulty. [Barz and Denzler §§3–5](https://arxiv.org/abs/1902.00423) examine a related concern in image data.

Within each sample we keep every model on identical rows. Multiply each within-class mean on unmatched rows by that class’s original test fraction and sum. This is [direct standardization](https://online.stat.psu.edu/stat507/Lesson04). Each class contributes its matched mean minus its unmatched mean, multiplied by its number of matches divided by the full test size. The sum equals full minus standardized. All quantities here use simulation labels. Rows for pairs subtract the second model.

### Raw log loss in nats per jet, lower is better

| Model or pair | Matching training | No training match | No match, original mix | Full test | Full − original mix |
| --- | ---: | ---: | ---: | ---: | ---: |
| M2v3 | 0.1437780 | 0.1428483 | 0.1428501 | 0.1428592 | +0.00000908 |
| B2 | 0.1493647 | 0.1459079 | 0.1459097 | 0.1459484 | +0.00003869 |
| B1 | 0.1474586 | 0.1453573 | 0.1453590 | 0.1453819 | +0.00002287 |
| M2v2 | 0.1386526 | 0.1470867 | 0.1470888 | 0.1469881 | -0.00010070 |
| C2 | 0.2060239 | 0.2040809 | 0.2040835 | 0.2041036 | +0.00002016 |
| M2v3 − B2 | -0.0055867 | -0.0030596 | -0.0030596 | -0.0030892 | -0.00002961 |
| M2v3 − B1 | -0.0036807 | -0.0025090 | -0.0025089 | -0.0025227 | -0.00001379 |

| Model or pair | Class | Matches | Mean | Others | Mean | Contribution |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M2v3 | QCD | 2,379 | 0.1615154 | 199,535 | 0.1645883 | -0.00001810 |
| M2v3 | Top | 2,348 | 0.1258064 | 199,738 | 0.1211304 | +0.00002718 |
| B2 | QCD | 2,379 | 0.1681834 | 199,535 | 0.1672027 | +0.00000577 |
| B2 | Top | 2,348 | 0.1302975 | 199,738 | 0.1246348 | +0.00003291 |
| B1 | QCD | 2,379 | 0.1678951 | 199,535 | 0.1661057 | +0.00001054 |
| B1 | Top | 2,348 | 0.1267524 | 199,738 | 0.1246300 | +0.00001234 |
| M2v2 | QCD | 2,379 | 0.1568357 | 199,535 | 0.1715402 | -0.00008659 |
| M2v2 | Top | 2,348 | 0.1202295 | 199,738 | 0.1226582 | -0.00001412 |
| C2 | QCD | 2,379 | 0.2367831 | 199,535 | 0.2352371 | +0.00000910 |
| C2 | Top | 2,348 | 0.1748585 | 199,738 | 0.1729564 | +0.00001105 |
| M2v3 − B2 | QCD | 2,379 | -0.0066680 | 199,535 | -0.0026144 | -0.00002387 |
| M2v3 − B2 | Top | 2,348 | -0.0044911 | 199,738 | -0.0035044 | -0.00000573 |
| M2v3 − B1 | QCD | 2,379 | -0.0063797 | 199,535 | -0.0015174 | -0.00002863 |
| M2v3 − B1 | Top | 2,348 | -0.0009460 | 199,738 | -0.0034996 | +0.00001484 |

| Pair | Rows | Loss difference | SE | Conditional 95% range |
| --- | ---: | ---: | ---: | ---: |
| M2v3 − B2 | Matching training | -0.0055867 | 0.0017813 | [-0.0090781, -0.0020954] |
| M2v3 − B2 | No training match | -0.0030596 | 0.0002050 | [-0.0034613, -0.0026579] |
| M2v3 − B1 | Matching training | -0.0036807 | 0.0018222 | [-0.0072521, -0.0001092] |
| M2v3 − B1 | No training match | -0.0025090 | 0.0002025 | [-0.0029058, -0.0021122] |

The [standard error](ablation-plan.md) and normal ranges treat the model pair and class counts as fixed. These pointwise ranges assume independence within classes. Shared simulation events could make them too narrow. No significance decision follows.

### Accuracy as a fraction, higher is better

| Model or pair | Matching training | No training match | No match, original mix | Full test | Full − original mix |
| --- | ---: | ---: | ---: | ---: | ---: |
| M2v3 | 0.9458430 | 0.9429163 | 0.9429153 | 0.9429505 | +0.00003521 |
| B2 | 0.9447853 | 0.9416464 | 0.9416455 | 0.9416832 | +0.00003769 |
| B1 | 0.9464777 | 0.9417141 | 0.9417131 | 0.9417698 | +0.00005670 |
| M2v2 | 0.9473239 | 0.9419019 | 0.9419009 | 0.9419653 | +0.00006441 |
| C2 | 0.9168606 | 0.9169791 | 0.9169765 | 0.9169777 | +0.00000125 |
| M2v3 − B2 | 0.0010578 | 0.0012698 | 0.0012698 | 0.0012673 | -0.00000248 |
| M2v3 − B1 | -0.0006347 | 0.0012022 | 0.0012022 | 0.0011807 | -0.00002149 |

| Model or pair | Class | Matches | Mean | Others | Mean | Contribution |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M2v3 | QCD | 2,379 | 0.9373686 | 199,535 | 0.9312552 | +0.00003600 |
| M2v3 | Top | 2,348 | 0.9544293 | 199,738 | 0.9545655 | -0.00000079 |
| B2 | QCD | 2,379 | 0.9344262 | 199,535 | 0.9299471 | +0.00002638 |
| B2 | Top | 2,348 | 0.9552811 | 199,738 | 0.9533339 | +0.00001132 |
| B1 | QCD | 2,379 | 0.9369483 | 199,535 | 0.9300373 | +0.00004070 |
| B1 | Top | 2,348 | 0.9561329 | 199,738 | 0.9533789 | +0.00001601 |
| M2v2 | QCD | 2,379 | 0.9382093 | 199,535 | 0.9301075 | +0.00004771 |
| M2v2 | Top | 2,348 | 0.9565588 | 199,738 | 0.9536843 | +0.00001671 |
| C2 | QCD | 2,379 | 0.8823035 | 199,535 | 0.8851079 | -0.00001651 |
| C2 | Top | 2,348 | 0.9518739 | 199,738 | 0.9488180 | +0.00001776 |
| M2v3 − B2 | QCD | 2,379 | 0.0029424 | 199,535 | 0.0013080 | +0.00000962 |
| M2v3 − B2 | Top | 2,348 | -0.0008518 | 199,738 | 0.0012316 | -0.00001211 |
| M2v3 − B1 | QCD | 2,379 | 0.0004203 | 199,535 | 0.0012178 | -0.00000470 |
| M2v3 − B1 | Top | 2,348 | -0.0017036 | 199,738 | 0.0011866 | -0.00001680 |

## Are validation scores aligned with assigned training labels?

The first 32,000 validation jets (panel A) contained 372 complete training matches. We excluded 0 with multiple training copies and 0 later validation copies. Panel B had 0 training matches. The 5 runs sharing training seed 42 have identical starting predictions and row order. Their training-label permutations differ. Only some matching training rows entered updates. Each half ends at a validation checkpoint. The other runs use one common assignment, so the assigned class cannot vary within input.

For each subset and state regress the predicted Top probability in percentage points on the binary class assigned to the matching training row. Include an intercept for each input and each fit, so consistently easy jets and shifts common to a fit are accounted for. In this balanced panel subtract the row and column means from each matrix and add back the grand mean. Divide the sum of products of these residuals by the sum of squared assignment residuals. See [two-way fixed effects, §7.6](https://metrics.svenotto.com/section07.html). Positive slopes indicate higher scores with a positive assigned target. Columns name the permutation seed omitted, with the full fit set first.

| Matches consumed | Jets | Step | All fits | Omit 1337 | Omit 1338 | Omit 1339 | Omit 1340 | Omit 1341 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First half | 29 | 0 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 |
| First half | 29 | 1,000 | -0.004951 | +0.000019 | +0.004687 | -0.015765 | -0.013607 | +0.000283 |
| First half | 29 | 2,000 | -0.001036 | -0.000556 | -0.001356 | +0.001616 | +0.000985 | -0.005812 |
| Second half | 40 | 0 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 |
| Second half | 40 | 1,000 | -0.011438 | -0.012420 | -0.004782 | -0.002120 | -0.015421 | -0.022539 |
| Second half | 40 | 2,000 | -0.002544 | -0.005160 | +0.000868 | -0.004685 | -0.005132 | +0.001614 |
| Either half | 69 | 0 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 |
| Either half | 69 | 1,000 | -0.010199 | -0.009089 | -0.002500 | -0.007819 | -0.016326 | -0.014986 |
| Either half | 69 | 2,000 | -0.002328 | -0.003714 | +0.000069 | -0.002666 | -0.003423 | -0.001748 |
| Unused | 303 | 0 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 |
| Unused | 303 | 1,000 | -0.005650 | -0.008802 | -0.001322 | -0.004801 | -0.007099 | -0.006140 |
| Unused | 303 | 2,000 | +0.000750 | +0.000471 | +0.000969 | -0.000350 | +0.001466 | +0.001181 |

The final consumed coefficient is slightly negative, below the unused coefficient. Its sign changes when omitting one fit. There is no stable positive alignment here. The second-half labels could not yet have been used as targets at the midpoint. They nevertheless have a nonzero midpoint association. A permutation changes the entire training assignment and outcomes share the same fitted networks. These small contrasts cannot isolate one target or measure [leave-one-out memorization](https://arxiv.org/abs/2008.03703). No confidence interval treats these observations as independent. This does not rescue the [historical control](validation-controls.md) or establish its original sample order.

## Verification

[The primary calculation](../../src/collider_ml/evaluation/overlap_records.py) checks digests, global first occurrences, label consistency, verification masks, consumed indices and targets. [The independent program](../../scripts/verify_overlap_loss.py) instead uses two-column [log softmax](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_softmax.html), row weights, a separate matching loop and [least squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lstsq.html) with explicit indicator columns. [Reproduction steps](../../docs/reproducibility.md).
