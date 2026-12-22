# Physical inputs and ranking at similar mass and multiplicity

This [post hoc plan](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/674751440413c07b2a925ad0f1e66191866ecf2c/reports/reviews/input-sensitivity-plan.md) was public before these calculations. Original model scores and the first validation-control results were already known. No model was trained, selected, recalibrated or evaluated on new examples in this analysis. The [original decisions](independent-review.md) stand.

## What happens to measured momenta?

A physical particle has positive energy $E$ and nonnegative squared mass $p^2=E^2-|\mathbf p|^2$. A jet needs positive total energy and **strictly** positive squared mass $P^2$ to have a rest frame, where $P$ is the sum of retained four-vectors. The [PDG kinematics review](https://pdg.lbl.gov/2024/reviews/rpp2024-rev-kinematics.pdf) uses these conventions. We evaluate the stored float32 inputs in float64 after the 128-particle cap. The [dataset check](../../scripts/audit_splits.py) reconstructs QG four-vectors in the massless approximation. Squaring nearly equal energy and momentum magnitudes and subtracting is sensitive to rounding. These records alone cannot identify the origin of each discrepancy.

In the tables, masses squared are in GeV². “Spacelike” counts individual negative squared masses. “Large deficit” counts $p^2<-10^{-5}E^2$, a descriptive cutoff. “Changed set” compares membership at the transverse-momentum cutoff to a stable full sort. “Invalid total” counts $P^0\leq0$ or $P^2\leq0$. The [implemented boost](../../src/collider_ml/data/lorentz.py) returns identity if $P^0\leq10^{-5}$ GeV or $P^2\leq10^{-10}$ GeV² and limits the speed to $1-10^{-11}$ in units of $c$. “With pairs” counts fallback rows with at least two constituents.

<!-- BEGIN domain -->
Of 4,018,000 jets across the six splits, 20 triggered the identity fallback and 0 of those had any off-diagonal pair. Stored constituents frequently have slightly negative squared mass. On the first 1,024 Top test jets, the FP32 logged pair-mass feature differs from the direct four-vector calculation by up to 20.18 log units with the hard floor and 0.05654 with the smooth offset, each relative to its own regularized reference. This check measures features. Its effect on AUC is unknown.

| Split | Jets | Particles | E ≤ 0 | Spacelike | Jets affected | Large deficit | Min p² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top train | 1,211,000 | 59,397,681 | 0 | 29,699,717 | 1,210,986 | 0 | -0.387645 |
| Top val | 403,000 | 19,777,000 | 0 | 9,888,029 | 402,997 | 0 | -0.391275 |
| Top test | 404,000 | 19,809,298 | 0 | 9,905,000 | 403,993 | 0 | -0.362725 |
| QG train | 1,600,000 | 69,254,915 | 0 | 34,627,242 | 1,599,963 | 0 | -0.258281 |
| QG val | 200,000 | 8,658,837 | 0 | 4,327,745 | 199,993 | 0 | -0.265857 |
| QG test | 200,000 | 8,665,540 | 0 | 4,332,037 | 199,996 | 0 | -0.242425 |

| Split | Capped | Cut ties | Changed set | Single | Min P² | Invalid total | Fallback | With pairs | Speed cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top train | 134 | 0 | 0 | 3 | -0.024246 | 1 | 1 | 0 | 0 |
| Top val | 43 | 0 | 0 | 1 | -0.0641755 | 1 | 1 | 0 | 0 |
| Top test | 48 | 0 | 0 | 3 | -0.196744 | 2 | 2 | 0 | 0 |
| QG train | 58 | 0 | 0 | 23 | -0.174714 | 11 | 11 | 0 | 0 |
| QG val | 9 | 0 | 0 | 3 | -0.0573006 | 2 | 2 | 0 | 0 |
| QG test | 7 | 0 | 0 | 5 | -0.0250692 | 3 | 3 | 0 | 0 |

The largest difference from the archived test masses was 6.492e-11 GeV.
<!-- END domain -->

### Checking the pair-mass identity

For physical constituents in the absence of clamps, the [rest-frame formula](../../docs/architecture.md) is algebraically equivalent to $(p_i+p_j)^2$. The [implementation](../../src/collider_ml/models/lund_bias.py) replaces a negative individual squared mass by zero in the rest-frame expression. To measure the difference, use all unordered pairs on the first 1,024 test jets per dataset, including pairs with small or negative direct squares. Compute $x=(p_i+p_j)^2/\mathrm{GeV}^2$ directly in detector coordinates in float64. Compare the logged feature with $\log(\max(x,10^{-10}))$ for the hard floor or $\log(1+\max(x,0))$ for the smooth offset. The latter is the mass feature only. The other four pair channels are outside this comparison.

<!-- BEGIN errors -->
| Test prefix | Features | Pairs | Direct < 0 | Either p² < 0 | Median | 99th pct. | Max | Max if both p² ≥ 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top | hard fp32 | 1,345,636 | 1,103 | 1,008,114 | 8.3266e-07 | 0.00090623 | 20.182 | 1.7123e-05 |
| Top | hard fp64 | 1,345,636 | 1,103 | 1,008,114 | 8.2375e-07 | 0.0009062 | 20.182 | 1.7404e-07 |
| Top | smooth fp32 | 1,345,636 | 1,103 | 1,008,114 | 3.8164e-07 | 0.00024353 | 0.056543 | 8.1487e-07 |
| Top | smooth fp64 | 1,345,636 | 1,103 | 1,008,114 | 3.7187e-07 | 0.00024352 | 0.056543 | 2.2045e-10 |
| QG | hard fp32 | 1,099,817 | 75 | 824,687 | 5.2281e-06 | 0.0062929 | 19.109 | 2.2806e-05 |
| QG | hard fp64 | 1,099,817 | 75 | 824,687 | 5.2287e-06 | 0.0062931 | 19.109 | 1.77e-07 |
| QG | smooth fp32 | 1,099,817 | 75 | 824,687 | 7.531e-07 | 0.00061275 | 0.043058 | 4.2339e-07 |
| QG | smooth fp64 | 1,099,817 | 75 | 824,687 | 7.5086e-07 | 0.00061276 | 0.043058 | 1.4487e-10 |
<!-- END errors -->

The last column was added **after** observing the large extremes. It restricts the maximum to pairs with both detector-frame constituent squares nonnegative. The much smaller differences in that subset are consistent with sensitivity to the clamping rule. The references also have different behavior near zero. Using double precision for the boost cannot restore information already lost in storage. There is no model-level intervention here, so no change in classification can be attributed to the offset.

[Source scan](../../scripts/audit_input_domain.py) · [Calculation](../../src/collider_ml/evaluation/input_domain.py) · [Results](../../results/_input_domain.json) · [Counterexamples](../../tests/test_input_domain.py)

## Can unrelated code reproduce the mass diagnostics?

A separate implementation reads the frozen score and mass arrays. It pools unbiased squared covariance estimates before taking a normalized square root and leaves out one block at a time for the standard error. It checks the histogram divergence using the entropy of the mixture minus the mean of the two entropies. For rejection it counts backgrounds at the signal order statistic and interpolates ties. This tests the arithmetic of the [local definitions](../standardized-methods-review.md#4-physics-diagnostics).

<!-- BEGIN mass_check -->
Across 8 panels, [dcor](https://dcor.readthedocs.io/en/latest/functions/dcor.u_distance_stats_sqr.html) 0.7, [SciPy entropy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html) and a signal order-statistic calculation reproduced the reported mass checks. The largest absolute difference across fields was 1.42e-14. Removing the histogram pseudocount changed Jensen–Shannon divergence by at most 5.88e-13 bits. [Independent calculation](../../scripts/audit_mass.py) · [All values and errors](../../results/_mass_crosscheck.json)

| Model | Signal kept | Label zero outside | Label zero passing | Passing outside | JSD without offset (bits) |
| --- | ---: | ---: | ---: | ---: | ---: |
| M2v3 | 50.0000% | 107 | 352 | 0 | 0.639733 |
| B2 | 50.0000% | 107 | 380 | 0 | 0.649775 |
| B1 | 50.0000% | 107 | 376 | 0 | 0.642373 |
| M2v2 | 50.0000% | 107 | 414 | 0 | 0.638293 |
| C2 | 50.0000% | 107 | 2130 | 3 | 0.652946 |
| C1a | 50.0000% | 107 | 81275 | 40 | 0.001606 |
| C1b | 50.0000% | 180 | 101379 | 135 | 0.224487 |
| M4a | 50.0000% | 3 | 2388 | 0 | 0.308759 |
<!-- END mass_check -->

“Outside” counts label-zero jets whose mass is outside the histogram range, including any removed from the passing histogram. Passing counts before binning include those jets. The passing and inclusive histograms are normalized separately. C1b uses the mass of the permuted feature row. Label zero then includes physical signal jets. Its value has no clean background interpretation.

[Counterexamples](../../tests/test_mass_sensitivity.py) also exercise scores that are almost constant or saturate a floating-point sigmoid. The [implementation](../../src/collider_ml/evaluation/diagnostics.py) keeps the probability scale for dependence up to a common translation and positive rescaling, computes the median probability cut in log space and ranks window jets by log odds. A single block supplies no estimate of dispersion. Near zero, clipping and the square root can make a jackknife error unreliable.


## How well can a simple observable rank these jets?

Mass and multiplicity can carry real information about jet type. They are also possible shortcuts if the goal is to learn other aspects of jet structure. We use every retained particle, including neutrals. [Gallicchio and Schwartz](https://arxiv.org/abs/1106.3076) study multiplicity including a charged-track measure. [Shimmin et al.](https://arxiv.org/abs/1703.03507) discuss mass dependence and distortion of background spectra. Within-bin discrimination does not measure mass sculpting, which is reported [separately](../standardized-methods-review.md).

We start with the [filtered test panels](../../results/_split_audit.json) and use raw log odds. Simple Top rankings use higher reconstructed mass, higher particle count, or smaller absolute distance to [172.5 GeV](https://pdg.lbl.gov/2025/reviews/rpp2024-rev-top-quark.pdf), a fixed reference mass. For QG the positive class is quarks and the simple rankings favor lower mass or fewer particles. We never reverse rankings after seeing their values. C1a retains physical inputs and shuffled **training** labels. C1b has permuted test inputs and cannot yield this physical comparison. The joint bins start at zero, with widths 10 GeV and five particles. The separate count analysis uses exact integer counts.

### What changes in the comparison?

ROC AUC is the probability that a positive example outranks a negative one, giving half credit for ties. A pooled calculation can compare jets of very different masses and counts. We first keep only bins with at least 50 jets per class. Then we compare jets within each eligible bin and average the bin AUCs with weights proportional to the positive count. The pooled columns on eligible rows separate some of the sample change from the effect of this weighting. With $m_b$ positives and $n_b$ negatives in bin $b$, let $h(s,t)=\mathbf{1}[s>t]+\tfrac12\mathbf{1}[s=t]$. Then

$$
A_b=\frac{1}{m_b n_b}\sum_{i\in b,+}\sum_{j\in b,-}h(s_i,s_j),
\qquad A_{\rm adj}=\sum_b w_b A_b,\qquad
w_b=\frac{m_b}{\sum_{b'}m_{b'}}.
$$

This is the empirical stratified calculation in [Janes, Longton and Pepe, Eq. 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC2758790/), with explicit midranks. A score constant within each bin gives exactly 0.5. All intervals are approximate pointwise 95% normal intervals. For each positive use its mean $h$ over negatives as a placement. Similarly average over positives for each negative. Write $S_{+,b}^2$ and $S_{-,b}^2$ for the two sample variances of placements. For the M2v3 minus B2 contrast, difference the two models' placements **for each jet** before calculating either variance. [DeLong et al.](https://pubmed.ncbi.nlm.nih.gov/3203132/) give the paired covariance calculation.

$$
\widehat{\mathrm{Var}}(A_{\rm adj})=\sum_b w_b^2\left(\frac{S_{+,b}^2}{m_b}+\frac{S_{-,b}^2}{n_b}\right).
$$

We sum independent stratum variances with squared weights because the strata are disjoint and the counts are held fixed. This approximation assumes independent jets. Multiple jets from related events, fitted weights, bin planning, generator effects and variation in the class mixture across samples are outside the uncertainty estimate. Pooled intervals use the ordinary two-sample calculation on the indicated rows. There is no interval for a zero variance estimate. No new family-wise test is made. The main [bootstrap analysis](independent-review.md) is unchanged.

![AUC from pooled and within-bin comparisons on the same eligible jets, with class support](../../assets/figures/conditional_auc.png)

<!-- BEGIN ranking -->
On the eligible Top jets pooled across joint bins, M2v3 scores 0.9617 and B2 scores 0.9599. The signed differences within strata across the three bin definitions range from +0.001138 to +0.003389. The failed shuffled-label control also ranks jets within the joint bins (C1a AUC 0.6141). Fine variation and other predictive features remain. Across the entire filtered QG set, lower constituent count gives 0.8397 and M4a gives 0.9145. At fixed count these become 0.5000 and 0.7989. These unfitted scalar rankings cannot replace a matched trained QG baseline.

| Task | Bins | Kept/total bins | Kept 0 | Kept 1 | Excluded 0 | Excluded 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Top | 10 GeV | 23/36 | 103,355 | 198,373 | 95,029 | 152 |
| Top | Exact count | 85/128 | 173,213 | 198,129 | 25,171 | 396 |
| Top | 10 GeV × 5 particles | 172/592 | 57,280 | 193,283 | 141,104 | 5,242 |
| QG | 10 GeV | 11/15 | 99,824 | 98,769 | 176 | 1,231 |
| QG | Exact count | 67/128 | 95,349 | 95,948 | 4,651 | 4,052 |
| QG | 10 GeV × 5 particles | 91/253 | 92,315 | 95,205 | 7,685 | 4,795 |

### Top · Pooled AUC on eligible jets

| Ranking | All filtered | 10 GeV | Exact count | 10 GeV × 5 particles |
| --- | ---: | ---: | ---: | ---: |
| M2v3 | 0.987294 [0.987038, 0.987549] | 0.975853 [0.975378, 0.976329] | 0.985648 [0.985359, 0.985938] | 0.961669 [0.960897, 0.962440] |
| B2 | 0.986724 [0.986461, 0.986988] | 0.974765 [0.974276, 0.975255] | 0.985004 [0.984706, 0.985302] | 0.959870 [0.959075, 0.960665] |
| B1 | 0.986818 [0.986556, 0.987079] | 0.974941 [0.974455, 0.975428] | 0.985109 [0.984813, 0.985406] | 0.960154 [0.959364, 0.960944] |
| M2v2 | 0.986719 [0.986455, 0.986983] | 0.974759 [0.974268, 0.975250] | 0.984999 [0.984700, 0.985298] | 0.959945 [0.959147, 0.960742] |
| C2 | 0.971697 [0.971246, 0.972149] | 0.945988 [0.945156, 0.946821] | 0.967910 [0.967399, 0.968422] | 0.911588 [0.910232, 0.912944] |
| C1a | 0.574308 [0.572537, 0.576079] | 0.580069 [0.577954, 0.582184] | 0.574466 [0.572633, 0.576299] | 0.591680 [0.589050, 0.594310] |
| Mass | 0.905884 [0.904772, 0.906996] | 0.819813 [0.817820, 0.821806] | 0.894777 [0.893532, 0.896023] | 0.718737 [0.715719, 0.721754] |
| Top mass proximity | 0.927265 [0.926424, 0.928106] | 0.864028 [0.862562, 0.865494] | 0.918129 [0.917186, 0.919071] | 0.794226 [0.792009, 0.796443] |
| Count | 0.703537 [0.701898, 0.705176] | 0.498501 [0.496258, 0.500744] | 0.663109 [0.661325, 0.664893] | 0.458830 [0.456010, 0.461651] |
| M2v3 − B2 | 0.000569 [0.000498, 0.000640] | 0.001088 [0.000952, 0.001224] | 0.000644 [0.000563, 0.000725] | 0.001799 [0.001565, 0.002032] |

### Top · Within-stratum AUC

| Ranking | 10 GeV | Exact count | 10 GeV × 5 particles |
| --- | ---: | ---: | ---: |
| M2v3 | 0.940506 [0.939155, 0.941856] | 0.974610 [0.974095, 0.975125] | 0.931362 [0.929554, 0.933170] |
| B2 | 0.937549 [0.936158, 0.938941] | 0.973472 [0.972941, 0.974002] | 0.927972 [0.926111, 0.929834] |
| B1 | 0.937965 [0.936580, 0.939350] | 0.973685 [0.973158, 0.974212] | 0.928503 [0.926652, 0.930353] |
| M2v2 | 0.937681 [0.936278, 0.939084] | 0.973470 [0.972940, 0.974000] | 0.927984 [0.926101, 0.929867] |
| C2 | 0.848847 [0.846375, 0.851319] | 0.941126 [0.940226, 0.942027] | 0.811271 [0.807746, 0.814796] |
| C1a | 0.580028 [0.576329, 0.583727] | 0.557546 [0.555537, 0.559556] | 0.614078 [0.609355, 0.618802] |
| Mass | 0.516550 [0.512727, 0.520373] | 0.875591 [0.874038, 0.877144] | 0.520179 [0.515408, 0.524949] |
| Top mass proximity | 0.539629 [0.535806, 0.543451] | 0.875185 [0.873925, 0.876445] | 0.539693 [0.534928, 0.544457] |
| Count | 0.321766 [0.317862, 0.325670] | 0.500000 (zero variance) | 0.484867 [0.480216, 0.489517] |
| M2v3 − B2 | 0.002956 [0.002511, 0.003402] | 0.001138 [0.000978, 0.001299] | 0.003389 [0.002743, 0.004036] |

### QG · Pooled AUC on eligible jets

| Ranking | All filtered | 10 GeV | Exact count | 10 GeV × 5 particles |
| --- | ---: | ---: | ---: | ---: |
| M4a | 0.914528 [0.913288, 0.915767] | 0.913823 [0.912574, 0.915073] | 0.910794 [0.909499, 0.912089] | 0.910349 [0.909038, 0.911660] |
| Lower mass | 0.737552 [0.735374, 0.739731] | 0.734520 [0.732322, 0.736718] | 0.720896 [0.718611, 0.723180] | 0.723050 [0.720753, 0.725346] |
| Lower count | 0.839723 [0.837998, 0.841448] | 0.838117 [0.836376, 0.839858] | 0.829944 [0.828125, 0.831764] | 0.829314 [0.827474, 0.831153] |

### QG · Within-stratum AUC

| Ranking | 10 GeV | Exact count | 10 GeV × 5 particles |
| --- | ---: | ---: | ---: |
| M4a | 0.867721 [0.864733, 0.870709] | 0.798851 [0.794330, 0.803371] | 0.785619 [0.780913, 0.790324] |
| Lower mass | 0.587067 [0.583427, 0.590708] | 0.497657 [0.492486, 0.502827] | 0.506968 [0.501748, 0.512189] |
| Lower count | 0.781170 [0.777834, 0.784505] | 0.500000 (zero variance) | 0.548343 [0.543255, 0.553431] |
<!-- END ranking -->

### Checks and interpretation

<!-- BEGIN crosscheck -->
[pROC](https://cran.r-project.org/package=pROC) 1.18.5 independently reproduced 91 AUC estimates or contrasts and their variances. Maximum absolute differences were 3.33e-16 for the estimates and 1.69e-21 for the variances. [R script](../../scripts/verify_auc.R) · [Verification record](../../results/_auc_crosscheck.tsv)
<!-- END crosscheck -->

A count-only ranking has no within-bin discrimination at fixed count. Coarser bins leave differences even in the matching variable. Adjusting for predictive features can also change the relationships among the remaining features and labels. These numbers do not estimate causal effects, validate a deployment threshold, recover an independent test set or show transfer to unseen generators.

[Archived scores](../../results/frozen/manifest.json) · [Python calculation](../../src/collider_ml/evaluation/conditional.py) · [Tests](../../tests/test_conditional.py) · [All estimates and variances](../../results/_conditional_auc.json) · [Reproduction](../../docs/reproducibility.md)
