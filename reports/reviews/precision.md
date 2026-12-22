# Can we resolve a small rejection gain?

**Post hoc sensitivity analysis.** The original [paired intervals](../summary.md) were already known. The [calculation plan](precision-plan.md) fixed all panels, comparisons and stream lengths before these new simulations. No checkpoint, outcome or original hypothesis decision changes.

## How much does the simulated interval move?

<!-- BEGIN precis -->
With 100,000 paired draws per panel, the M2v3 minus B2 R50 interval is [+3.01, +84.67] on the full sample and [+1.47, +84.06] after filtering. In independent batches of 2,000 draws, the respective lower bounds were positive in 47/50 and 39/50 batches. This measures simulation variability on fixed scores. It cannot resolve uncertainty from the original split, training or adaptive selection.
<!-- END precis -->

Each row compares M2v3 with the stated model on exactly the same Top test jets. R50 and R30 are the reciprocal fractions of background jets passing the cut at 50% and 30% signal efficiency. Higher is better. The first interval is the [original audit interval](../../results/_score_audit.json). The second pools all new simulations. Both use the 2.5th and 97.5th percentiles and keep the class counts fixed. **MC lower** and **MC upper** give pointwise 95% Monte Carlo intervals for the lower and upper population quantiles of that conditional bootstrap distribution. “Lower > 0” counts simulation blocks with positive lower endpoints. It is neither evidence from additional jets nor a p-value.

<!-- BEGIN intervals -->
| Comparator | Panel | Metric | Observed Δ | CI, 2,000 | CI, 100,000 | MC lower | MC upper | Lower > 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B2 | full | R50 | +42.27 | [+0.00, +84.35] | [+3.01, +84.67] | [+2.87, +3.20] | [+84.27, +85.08] | 47/50 |
| B2 | full | R30 | +53.36 | [-335.91, +506.96] | [-336.96, +496.02] | [-341.30, -333.25] | [+493.59, +497.47] | 0/50 |
| B2 | filtered | R50 | +41.50 | [+2.62, +83.75] | [+1.47, +84.06] | [+1.37, +1.55] | [+83.68, +84.43] | 39/50 |
| B2 | filtered | R30 | +83.38 | [-315.84, +556.64] | [-314.34, +546.99] | [-316.08, -308.50] | [+541.20, +553.78] | 0/50 |
| B1 | full | R50 | +36.61 | [-10.47, +81.40] | [-8.43, +80.47] | [-8.80, -8.13] | [+80.09, +80.93] | 0/50 |
| B1 | full | R30 | +199.82 | [-165.47, +665.65] | [-172.83, +672.74] | [-177.30, -171.91] | [+665.65, +674.85] | 0/50 |
| B1 | filtered | R50 | +35.74 | [-5.99, +80.00] | [-8.41, +80.44] | [-8.79, -8.03] | [+80.00, +80.85] | 0/50 |
| B1 | filtered | R30 | +210.12 | [-186.35, +713.23] | [-183.83, +708.95] | [-187.86, -179.94] | [+704.87, +713.71] | 0/50 |
| M2v2 | full | R50 | +85.90 | [+40.28, +129.32] | [+40.72, +131.44] | [+40.39, +41.13] | [+131.11, +131.93] | 50/50 |
| M2v2 | full | R30 | +348.69 | [-32.23, +823.72] | [-27.62, +824.06] | [-31.16, -25.78] | [+822.61, +824.72] | 0/50 |
| M2v2 | filtered | R50 | +88.32 | [+44.25, +129.66] | [+43.00, +133.58] | [+42.62, +43.41] | [+133.11, +134.01] | 50/50 |
| M2v2 | filtered | R30 | +406.33 | [+37.36, +893.12] | [+25.91, +895.71] | [+24.22, +28.45] | [+894.46, +904.77] | 45/50 |
<!-- END intervals -->

A percentile interval can move because different simulated draws fall near a boundary. This matters when very few background jets pass and rejection changes in discrete steps. The [implementation](../../src/collider_ml/evaluation/precision.py) sorts each model’s scores once and resamples event multiplicities. It finds the first threshold that reaches the target signal efficiency, including fractional ties, on each draw. We verified equality to direct recomputation on [exhaustive small examples](../../tests/test_precision.py). We bound uncertainty in each endpoint with binomial order statistics, including the possibility of atoms. The [derivation](precision-plan.md) explains the ranks. [Hesterberg §3.6](https://arxiv.org/abs/1411.5279) · [Quantile simulation accuracy](https://pmc.ncbi.nlm.nih.gov/articles/PMC9197539/)

More draws improve numerical precision. They leave the coverage properties of the percentile method, repeated jets, event dependence, model selection, training variance and the ambiguity about multiple testing unresolved. Use the same cautions for a slightly positive or slightly negative lower bound. No interval here combines variation across fits and jets.

## What could the planned number of seeds detect?

Let $D_i$ be a difference between two models trained with the same seed under a fixed matching scheme. For this **design illustration only**, suppose independent normal $D_i$ with fixed population mean $\mu$, standard deviation $\sigma>0$ and standardized effect $\delta=\mu/\sigma$. With $n$ pairs the paired t statistic has $n-1$ degrees of freedom and noncentrality $\delta\sqrt n$. The rejection probability for the two-sided test is the probability that its absolute value exceeds the central t critical value. Squaring gives a [noncentral F statistic](https://docs.scipy.org/doc/scipy/tutorial/stats/continuous_ncf.html) with degrees of freedom $1,n-1$ and noncentrality $n\delta^2$, since the square of the shifted standard normal numerator is noncentral chi-squared. This avoids numerical cancellation in the small tail.

We compare a single 5% test with the first threshold under Holm for six tests, as a sensitivity illustration. The [registration](../preregistration.md) mentions this family size but leaves the family ambiguous. These are separate power calculations for individual paired t-tests. They supply no joint power guarantee for both co-primary outcomes, independent-sample Welch tests or the entire Holm procedure.

<!-- BEGIN power -->
| Pairs | Test size | Power | Required absolute δ | R check | Smallest sign p |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.050000 | 80% | 3.2640 | 3.2640 | 0.2500 |
| 3 | 0.008333 | 80% | 8.0194 | 8.0194 | 0.2500 |
| 5 | 0.050000 | 80% | 1.6820 | 1.6820 | 0.0625 |
| 5 | 0.008333 | 80% | 2.7593 | 2.7593 | 0.0625 |

[R](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/power.t.test.html) 4.3.3 (strict two-tailed) agrees on the required effect to 1.17e-11 in absolute value. An additional [statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.stats.power.TTestPower.power.html) 0.15.0 calculation checks the power at those effects. For 3 pairs at level 0.008333, the two-sided statsmodels power was nonfinite. Its upper tail alone was 0.800000000. The lower tail is at most 3.64e-44 because the normal numerator must be negative. Both R and the squared statistic include both tails.
<!-- END power -->

For scale, even an exact paired sign-flip test with independent, symmetric, nonzero differences and equally likely signs has only $2^n$ assignments. The most extreme absolute mean is shared by at least the all-positive and all-negative assignments, giving minimum two-sided $p=2/2^n$ in the absence of further ties. This illustrates the resolution of a **different** test. It places no bound on a t-test p-value. [Paired permutations](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)

No seed variance can be estimated from the single benchmark pair. The shuffled-label fits answer another question. For a new study, define a minimum useful absolute gain and obtain independent pilot estimates of paired training variability before choosing a sample size and deciding which outcomes must improve together.

[All draws](../../results/_precision_draws.npz) · [Intervals, block results and power](../../results/_precision.json) · [R reference](../../results/_power_reference.tsv) · [Driver](../../scripts/audit_precision.py) · [R check](../../scripts/verify_power.R) · [Reproduction](../../docs/reproducibility.md#check-interval-simulation-and-design-sensitivity)
