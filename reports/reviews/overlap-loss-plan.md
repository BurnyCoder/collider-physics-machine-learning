# What do the repeated Top inputs contribute?

Post hoc, descriptive audit on frozen arrays. The [overall and filtered scores](direct-comparisons.md), [training overlap and stricter exclusions](top-source-overlap.md) and [label controls](validation-controls.md) are known. Specify these decompositions before computing them. No further model selection, training or inference. They evaluate different questions from the [original hypotheses](../preregistration.md).

## Full test sample

Following the concern in [Barz and Denzler §§3–5](https://arxiv.org/abs/1902.00423), examine the duplicate subset itself. Use all five Top classifiers trained with true labels and the original source order. Define a match by the [complete unordered four-vector key](../../results/_source_overlap.json). Require identical membership to the saved train-match mask and consistent truth labels. Keep validation-only matches and repeats within test in the non-training-match group if absent from training. This partition quantifies one source of overlap. Retain the earlier, stricter comparisons as well.

Compute uncalibrated log loss (primary diagnostic), accuracy and row counts separately in each true class and match stratum. Also show pooled metrics and the M2v3 minus B1 and B2 loss contrasts. Use simulation labels and stable natural logs. Match status is an observed property. Differences in difficulty, sample generation and duplicated measurement may all confound it.

Let $n_c$ be the number of test rows of class $c$, $m_c$ the number matched to training, $N=\sum_c n_c$ and $U_c,M_c$ the means for unmatched and matched rows. The difference between the recorded mean and the unmatched mean standardized to the same test class proportions is

$$
\bar L - \sum_c (n_c/N) U_c = \sum_c (m_c/N)(M_c-U_c).
$$

Cross-check via direct averaging. Apply the same identity to binary correctness and paired differences. This is an exact decomposition on fixed rows. It cannot identify the outcome after retraining without duplicates. Do not equate any discrepancy with the causal effect of leakage. Include pointwise normal ranges for paired loss differences within strata, conditional on observed class counts, using the [within-class calculation](ablation-plan.md). Correlated events or copies may make them too narrow. No significance decision.

## Shuffled training labels

Use [validation panel A](validation-control-protocol.md), the only control panel admitting training matches. Check panel B has none. For each exact input that appears once in training and in A, retain only the first matching validation row. Report any losses to these restrictions. Use all five pre-existing shuffled-label fits with training seed 42. They share initialization and training order while assigning different targets. The other slice varies training seed with the same labels and cannot identify the within-input relationship to the assigned class here.

Partition by actual use of the matched training index in the recorded stream. Report all inputs consumed in the first half, those in the second half and those never consumed. Also combine the first two for the main descriptive contrast. In each set and at each saved state (initialization, midpoint and fixed endpoint), regress predicted Top probability on the shuffled binary class assigned to the matching training row with [input and fit fixed effects](https://metrics.svenotto.com/section07.html). Subtract both row and column means and restore the grand mean. Verify against explicit indicator variables. Report the coefficient in percentage points, undefined where no variation remains. Initial probabilities must be identical across fits. The primary comparison is the final coefficient on consumed versus unconsumed matches. Show sensitivity to omitting each fit. A positive coefficient larger for consumed rows would be consistent with some alignment to assigned labels. Report the opposite pattern or indeterminate results equally.

The same model supplies many predictions and each permutation changes many targets together. This analysis does not measure a leave-one-out effect, estimate [Feldman and Zhang’s memorization statistic](https://arxiv.org/abs/2008.03703) or establish that a neural network stored any particular example. The overlapping slices, few fits and repeated rows preclude treating these predictions as independent trials. No p-values or claims about a population of training seeds. Do not extrapolate to the historical control without a captured input order.
