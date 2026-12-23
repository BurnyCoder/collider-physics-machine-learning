# Can rough jet properties account for the direction of the rankings?

[Design recorded before this calculation](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/4d93c32/reports/reviews/control-ranking-plan.md) · [Control training and panel definitions](validation-controls.md) · [Code](../../src/collider_ml/evaluation/control_ranks.py) · [All results](../../results/controls/ranks.json) · [Reproduce](../../docs/reproducibility.md#reconstruct-the-pooled-auc-reference)

## Question

A network can assign scores that vary with the mass or particle count of a jet, even before training. In this simulated sample the two classes have different distributions of those observables. A score that increases with a property typical of signal can rank signal above background. A decreasing score can reverse that order. Shuffling *training* labels leaves these relations on validation jets intact. The direction and size of the [control results](validation-controls.md) were already public when we posed this question.

We therefore keep every score fixed and change only how **evaluation** labels are assigned. We ask how the pooled area under the receiver operating characteristic curve (AUC) changes on average if signal and background keep their original counts in every bin. The comparison with a fully random assignment is descriptive. All controls share jets and some share training randomness.

## Findings on panel B

<!-- BEGIN measurements -->
On validation panel B, for 9 of 9 final shuffled-training-label controls, reassigning evaluation labels within mass and particle-count bins gave an average AUC closer to the observed AUC than the unrestricted mean of 0.5. Observed minus expected AUC ranged from -0.010088 to +0.023323. Our original label control C1a still scored 0.573954 against a joint-bin mean of 0.544775 on B. The remaining gap has no unique explanation. This post hoc check cannot rule out leakage.

Same 32,000 jets throughout, with 16,226 signal and 15,774 background jets. Only jets in mixed bins can change class. The joint partition also coarsens count.

| Labels shuffled within | Bins | One class | Rows in mixed bins | Fixed rows |
| --- | ---: | ---: | ---: | ---: |
| Unrestricted | 1 | 0 | 32,000 | 0 |
| Mass | 33 | 8 | 25,945 | 6,055 |
| Count | 120 | 20 | 30,917 | 1,083 |
| Joint | 451 | 174 | 24,434 | 7,566 |

![Observed pooled AUC, joint-bin mean and signed differences for the final controls and two context rows](../../assets/figures/rank_reference.png)

The first column gives training seed / permutation seed and optimizer step. The four reference columns give the mean ± one randomization SD. The last column subtracts the joint mean from the observed value. Training seed fixes the initialization and order, so repeated starts in the table supply no independent replications.

| State | Observed | Unrestricted | Mass | Count | Joint | Difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cell 1 · 42/1337 · 0 | 0.360922 | 0.500000 ± 0.003228 | 0.326808 ± 0.001651 | 0.318428 ± 0.001653 | 0.363490 ± 0.000993 | -0.002568 |
| Cell 1 · 42/1337 · 1,000 | 0.264626 | 0.500000 ± 0.003228 | 0.284147 ± 0.001664 | 0.396732 ± 0.002589 | 0.293304 ± 0.001530 | -0.028678 |
| Cell 1 · 42/1337 · 2,000 | 0.432102 | 0.500000 ± 0.003228 | 0.446791 ± 0.001805 | 0.478958 ± 0.002809 | 0.441235 ± 0.001687 | -0.009133 |
| Cell 2 · 42/1338 · 0 | 0.360922 | 0.500000 ± 0.003228 | 0.326808 ± 0.001651 | 0.318428 ± 0.001653 | 0.363490 ± 0.000993 | -0.002568 |
| Cell 2 · 42/1338 · 1,000 | 0.648834 | 0.500000 ± 0.003228 | 0.659430 ± 0.001732 | 0.656637 ± 0.002150 | 0.630395 ± 0.001318 | +0.018439 |
| Cell 2 · 42/1338 · 2,000 | 0.648589 | 0.500000 ± 0.003228 | 0.640144 ± 0.001813 | 0.598541 ± 0.002637 | 0.625267 ± 0.001630 | +0.023323 |
| Cell 3 · 42/1339 · 0 | 0.360922 | 0.500000 ± 0.003228 | 0.326808 ± 0.001651 | 0.318428 ± 0.001653 | 0.363490 ± 0.000993 | -0.002568 |
| Cell 3 · 42/1339 · 1,000 | 0.446111 | 0.500000 ± 0.003228 | 0.435873 ± 0.001935 | 0.471627 ± 0.002774 | 0.453124 ± 0.001782 | -0.007013 |
| Cell 3 · 42/1339 · 2,000 | 0.648858 | 0.500000 ± 0.003228 | 0.677323 ± 0.001640 | 0.682117 ± 0.001638 | 0.640760 ± 0.000976 | +0.008098 |
| Cell 4 · 42/1340 · 0 | 0.360922 | 0.500000 ± 0.003228 | 0.326808 ± 0.001651 | 0.318428 ± 0.001653 | 0.363490 ± 0.000993 | -0.002568 |
| Cell 4 · 42/1340 · 1,000 | 0.737048 | 0.500000 ± 0.003228 | 0.732791 ± 0.001662 | 0.617843 ± 0.002550 | 0.725161 ± 0.001539 | +0.011887 |
| Cell 4 · 42/1340 · 2,000 | 0.612589 | 0.500000 ± 0.003228 | 0.664483 ± 0.001629 | 0.684648 ± 0.001415 | 0.622677 ± 0.000794 | -0.010088 |
| Cell 5 · 42/1341 · 0 | 0.360922 | 0.500000 ± 0.003228 | 0.326808 ± 0.001651 | 0.318428 ± 0.001653 | 0.363490 ± 0.000993 | -0.002568 |
| Cell 5 · 42/1341 · 1,000 | 0.697942 | 0.500000 ± 0.003228 | 0.703369 ± 0.001648 | 0.654596 ± 0.002140 | 0.676910 ± 0.001303 | +0.021032 |
| Cell 5 · 42/1341 · 2,000 | 0.421187 | 0.500000 ± 0.003228 | 0.419500 ± 0.001866 | 0.442153 ± 0.002798 | 0.429175 ± 0.001750 | -0.007987 |
| Cell 6 · 0/1337 · 0 | 0.304111 | 0.500000 ± 0.003228 | 0.270885 ± 0.001549 | 0.313446 ± 0.001413 | 0.307077 ± 0.000886 | -0.002965 |
| Cell 6 · 0/1337 · 1,000 | 0.600950 | 0.500000 ± 0.003228 | 0.612393 ± 0.001719 | 0.630409 ± 0.002564 | 0.603919 ± 0.001525 | -0.002969 |
| Cell 6 · 0/1337 · 2,000 | 0.353346 | 0.500000 ± 0.003228 | 0.327972 ± 0.001698 | 0.340432 ± 0.002066 | 0.357455 ± 0.001287 | -0.004109 |
| Cell 7 · 1/1337 · 0 | 0.679078 | 0.500000 ± 0.003228 | 0.720104 ± 0.001539 | 0.694928 ± 0.001005 | 0.678930 ± 0.000613 | +0.000148 |
| Cell 7 · 1/1337 · 1,000 | 0.590770 | 0.500000 ± 0.003228 | 0.641194 ± 0.001653 | 0.684239 ± 0.001469 | 0.598615 ± 0.000752 | -0.007845 |
| Cell 7 · 1/1337 · 2,000 | 0.581017 | 0.500000 ± 0.003228 | 0.628867 ± 0.001679 | 0.670718 ± 0.001776 | 0.589631 ± 0.000971 | -0.008614 |
| Cell 8 · 2/1337 · 0 | 0.701926 | 0.500000 ± 0.003228 | 0.729790 ± 0.001551 | 0.686007 ± 0.001572 | 0.697430 ± 0.000978 | +0.004496 |
| Cell 8 · 2/1337 · 1,000 | 0.607960 | 0.500000 ± 0.003228 | 0.592247 ± 0.001759 | 0.479118 ± 0.002737 | 0.587167 ± 0.001614 | +0.020793 |
| Cell 8 · 2/1337 · 2,000 | 0.316607 | 0.500000 ± 0.003228 | 0.289090 ± 0.001609 | 0.325385 ± 0.001830 | 0.319249 ± 0.001162 | -0.002642 |
| Cell 9 · 3/1337 · 0 | 0.336775 | 0.500000 ± 0.003228 | 0.294067 ± 0.001568 | 0.305608 ± 0.000969 | 0.336940 ± 0.000556 | -0.000165 |
| Cell 9 · 3/1337 · 1,000 | 0.671877 | 0.500000 ± 0.003228 | 0.704786 ± 0.001599 | 0.681794 ± 0.001604 | 0.669317 ± 0.000992 | +0.002560 |
| Cell 9 · 3/1337 · 2,000 | 0.407009 | 0.500000 ± 0.003228 | 0.381285 ± 0.001787 | 0.366141 ± 0.002325 | 0.409936 ± 0.001422 | -0.002927 |
| C1a · archived | 0.573954 | 0.500000 ± 0.003228 | 0.546491 ± 0.001867 | 0.523705 ± 0.002802 | 0.544775 ± 0.001731 | +0.029179 |
| M2v3 · archived | 0.985948 | 0.500000 ± 0.003228 | 0.905108 ± 0.001001 | 0.642485 ± 0.002476 | 0.925625 ± 0.000793 | +0.060323 |

[Independent R calculation](../../results/controls/rank_crosscheck.tsv) with R 4.3.3, coin 1.4.3, libcoin 1.0.10, pROC 1.18.5. Across 116 state and partition combinations the largest absolute discrepancy in AUC, mean or SD before display rounding was 2.22e-16.
<!-- END measurements -->

## What the assignments preserve

Use the [stored assessment indices](../../results/controls/rank_inputs.json) in order, raw positive minus negative logits, and the same jets in all comparisons. From the [capped inputs](../../docs/datasets.md), let $m$ be jet mass in GeV and $N$ the physical constituent count. The four partitions are one unrestricted group, $\lfloor m/10\rfloor$, exact $N$, and $(\lfloor m/10\rfloor,\lfloor N/5\rfloor)$. For the joint comparison the class counts remain fixed separately in every mass and count bin. The exact-count partition is finer along the count axis. Changes across columns cannot be added to isolate the effect of either variable.

Both archived models are shown for context. Our original C1a control used [panel A for selection](validation-control-protocol.md). Our true-label M2v3 run used a [larger prefix](../experiments/t1_m2_c3_top_muon_reg_s42/experiment.md) that overlaps B. Its row reuses development data. Only the archived validation arrays enter this calculation. No new jet, fit or selection decision enters the study.

## Exact moments

Let $r_i$ be the global ascending midrank of the score of jet $i$, starting at one. Give tied observations the [mean rank](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rankdata.html) across all rows. With $n_1$ positive and $n_0$ negative jets, $D=n_1 n_0$ and $b=n_1(n_1+1)/2$, the fraction of correctly ordered cross-class pairs, with half credit for ties, is

$$
A = \frac{\sum_i y_i r_i-b}{D}.
$$

For bin $g$ of size $n_g$, choose $k_g$ positives uniformly without replacement, independently between bins. Each indicator has mean $k_g/n_g$ and variance $v_g=k_g(n_g-k_g)/n_g^2$. The sum of the indicators is constant, so by symmetry distinct indicators in that bin have covariance $-v_g/(n_g-1)$ for $n_g>1$. Expanding the variance of the rank sum around the bin mean rank $\bar r_g$ gives

$$
\mathbb E_\pi A = \frac{\sum_g k_g\bar r_g-b}{D},\qquad
\operatorname{Var}_\pi A=
\frac{1}{D^2}\sum_{g:n_g>1}\frac{k_g(n_g-k_g)}{n_g(n_g-1)}
\sum_{i\in g}(r_i-\bar r_g)^2.
$$

These are the scalar linear-statistic moments in [Hothorn et al., Appendix A](https://www.jstatsoft.org/article/view/v028i08). A one-class bin, including a singleton, has zero variance and contributes all its positive ranks to the numerator. The unrestricted mean is exactly one half. This differs from [within-bin AUC](input-sensitivity.md), which compares pairs from the same eligible bin only. Pooled ranks include cross-bin pairs even when no labels can change.

## Independent checks and limits

The [Python implementation](../../src/collider_ml/evaluation/rank_records.py) checks score archives, identities, archived AUCs and bin membership. [Small exhaustive tests](../../tests/test_control_ranks.py) check all assignments, ties and pure bins against [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html). The [R script](../../scripts/verify_control_ranks.R) rebuilds the group labels and ranks from scores, uses [pROC](https://cran.r-project.org/package=pROC) with fixed direction and feeds global ranks on mixed rows to [coin](https://cran.r-project.org/package=coin), which uses [libcoin](https://cran.r-project.org/package=libcoin). It adds fixed positive ranks separately to retain singleton contributions.

A smaller discrepancy is consistent with the ranking following class differences across the bins. The residual can reflect finer variation inside a bin, other features, dependence between jets, or selection. Preserving frequencies also fixes many labels outright. A small permutation SD describes possible assignments for these scores and counts. It gives neither a confidence interval over new jets nor a measure of variation across training seeds. [Restricted permutations have causal limitations](https://arxiv.org/abs/1911.05139). We draw no causal conclusion about how these networks formed a score, perform no hypothesis test here and retain the original failed control criterion.
