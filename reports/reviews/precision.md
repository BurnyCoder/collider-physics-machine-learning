# Can we resolve a small rejection gain?

**Post hoc sensitivity analysis.** The original [paired intervals](../summary.md) were already known. The [calculation plan](precision-plan.md) fixed all panels, comparisons and stream lengths before these new simulations. No checkpoint, outcome or original hypothesis decision changes.

## How much does the simulated interval move?

<!-- BEGIN precis -->
<!-- END precis -->

Each row compares M2v3 with the stated model on exactly the same Top test jets. R50 and R30 are the reciprocal fractions of background jets passing the cut at 50% and 30% signal efficiency. Higher is better. The first interval is the [original audit interval](../../results/_score_audit.json). The second pools all new simulations. Both use the 2.5th and 97.5th percentiles and keep the class counts fixed. **MC lower** and **MC upper** give pointwise 95% Monte Carlo intervals for the lower and upper population quantiles of that conditional bootstrap distribution. “Lower > 0” counts simulation blocks with positive lower endpoints. It is neither evidence from additional jets nor a p-value.

<!-- BEGIN intervals -->
<!-- END intervals -->

A percentile interval can move because different simulated draws fall near a boundary. This matters when very few background jets pass and rejection changes in discrete steps. The [implementation](../../src/collider_ml/evaluation/precision.py) sorts each model’s scores once and resamples event multiplicities. It finds the first threshold that reaches the target signal efficiency, including fractional ties, on each draw. We verified equality to direct recomputation on [exhaustive small examples](../../tests/test_precision.py). We bound uncertainty in each endpoint with binomial order statistics, including the possibility of atoms. The [derivation](precision-plan.md) explains the ranks. [Hesterberg §3.6](https://arxiv.org/abs/1411.5279) · [Quantile simulation accuracy](https://pmc.ncbi.nlm.nih.gov/articles/PMC9197539/)

More draws improve numerical precision. They leave the coverage properties of the percentile method, repeated jets, event dependence, model selection, training variance and the ambiguity about multiple testing unresolved. Use the same cautions for a slightly positive or slightly negative lower bound. No interval here combines variation across fits and jets.

## What could the planned number of seeds detect?

Let $D_i$ be a difference between two models trained with the same seed under a fixed matching scheme. For this **design illustration only**, suppose independent normal $D_i$ with fixed population mean $\mu$, standard deviation $\sigma>0$ and standardized effect $\delta=\mu/\sigma$. With $n$ pairs the paired t statistic has $n-1$ degrees of freedom and noncentrality $\delta\sqrt n$. The rejection probability for the two-sided test is the probability that its absolute value exceeds the central t critical value. Squaring gives a [noncentral F statistic](https://docs.scipy.org/doc/scipy/tutorial/stats/continuous_ncf.html) with degrees of freedom $1,n-1$ and noncentrality $n\delta^2$, since the square of the shifted standard normal numerator is noncentral chi-squared. This avoids numerical cancellation in the small tail.

We compare a single 5% test with the first threshold under Holm for six tests, as a sensitivity illustration. The [registration](../preregistration.md) mentions this family size but leaves the family ambiguous. These are separate power calculations for individual paired t-tests. They supply no joint power guarantee for both co-primary outcomes, independent-sample Welch tests or the entire Holm procedure.

<!-- BEGIN power -->
<!-- END power -->

For scale, even an exact paired sign-flip test with independent, symmetric, nonzero differences and equally likely signs has only $2^n$ assignments. The most extreme absolute mean is shared by at least the all-positive and all-negative assignments, giving minimum two-sided $p=2/2^n$ in the absence of further ties. This illustrates the resolution of a **different** test. It places no bound on a t-test p-value. [Paired permutations](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)

No seed variance can be estimated from the single benchmark pair. The shuffled-label fits answer another question. For a new study, define a minimum useful absolute gain and obtain independent pilot estimates of paired training variability before choosing a sample size and deciding which outcomes must improve together.

[All draws](../../results/_precision_draws.npz) · [Intervals, block results and power](../../results/_precision.json) · [R reference](../../results/_power_reference.tsv) · [Driver](../../scripts/audit_precision.py) · [R check](../../scripts/verify_power.R) · [Reproduction](../../docs/reproducibility.md#check-interval-simulation-and-design-sensitivity)
