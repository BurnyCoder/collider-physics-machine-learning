# Do the linear probes measure the quantities claimed?

**Post hoc definition check.** A linear probe is a regression from a fixed representation to a property of the input jet. A high score means that a linear function can recover the property on these rows. This alone cannot establish that the classifier uses it. The [analysis plan](probe-check-plan.md) preceded the new calculations and followed the original [probe replay](released-weights.md). The classifier and its test comparisons remain frozen.

## Which axes define the substructure targets?

For each number of axes $N$, the observable $\tau_N$ is the transverse-momentum-weighted mean distance to the nearest axis, divided by the task radius. A small value means the particles lie close to those axes. The ratios $\tau_{21}$ and $\tau_{32}$ divide successive measurements, with denominators floored at $10^{-6}$ here. See [Thaler and Van Tilburg, §2](https://arxiv.org/pdf/1011.2268) and the [pinned library](https://pypi.org/project/fastjet/3.5.3.0/).

The [historical implementation](../../src/collider_ml/evaluation/diagnostics.py) uses pseudorapidity and five weighted Lloyd iterations. Its centroid update minimizes a sum of squared distances for fixed assignments. It need not minimize the first-power distance in the observable. The [reference implementation](../../scripts/fastjet_tau.cc) calls [FastJet contrib](https://fastjet.fr/contrib/) with exclusive $k_t$ axes, E-scheme recombination, no refinement and the normalized measure with angular exponent one. It uses rapidity and periodic azimuth. It also recomputes the distances from the returned axes and checks analytic examples. Axes and coordinates can both change.

<!-- BEGIN shapes -->
| Prefix | Radius | Target | Jets | Mean abs. Δ | Max abs. Δ | Rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| top-val | 0.8 | tau1 | 2,000 | 0.000408 | 0.004599 | 0.999964 |
| top-val | 0.8 | tau2 | 2,000 | 0.006276 | 0.129878 | 0.983805 |
| top-val | 0.8 | tau3 | 2,000 | 0.004074 | 0.146574 | 0.982356 |
| top-val | 0.8 | tau21 | 2,000 | 0.030756 | 0.446949 | 0.942579 |
| top-val | 0.8 | tau32 | 2,000 | 0.053639 | 0.706047 | 0.877087 |
| top-test | 0.8 | tau1 | 2,000 | 0.000405 | 0.004611 | 0.999969 |
| top-test | 0.8 | tau2 | 2,000 | 0.005834 | 0.117948 | 0.985597 |
| top-test | 0.8 | tau3 | 2,000 | 0.003736 | 0.065311 | 0.985060 |
| top-test | 0.8 | tau21 | 2,000 | 0.030902 | 0.489383 | 0.940040 |
| top-test | 0.8 | tau32 | 2,000 | 0.052354 | 0.468535 | 0.879625 |
| qg_exp-val | 0.4 | tau1 | 2,000 | 0.000077 | 0.001308 | 0.999998 |
| qg_exp-val | 0.4 | tau2 | 2,000 | 0.003861 | 0.109940 | 0.987515 |
| qg_exp-val | 0.4 | tau3 | 2,000 | 0.003569 | 0.040633 | 0.985383 |
| qg_exp-val | 0.4 | tau21 | 2,000 | 0.046405 | 0.497243 | 0.931636 |
| qg_exp-val | 0.4 | tau32 | 2,000 | 0.066260 | 0.445362 | 0.576082 |
| qg_exp-test | 0.4 | tau1 | 2,000 | 0.000076 | 0.001324 | 0.999998 |
| qg_exp-test | 0.4 | tau2 | 2,000 | 0.003689 | 0.096906 | 0.987055 |
| qg_exp-test | 0.4 | tau3 | 2,000 | 0.003647 | 0.042717 | 0.985752 |
| qg_exp-test | 0.4 | tau21 | 2,000 | 0.044669 | 0.465839 | 0.931899 |
| qg_exp-test | 0.4 | tau32 | 2,000 | 0.067235 | 0.457561 | 0.575096 |
<!-- END shapes -->

The comparison is paired by jet on the original prefixes before overlap filtering. The columns give the mean absolute difference, maximum absolute difference and [Spearman rank correlation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html). A correlation rounded to unity can coexist with different numerical values. [Targets and digests](../../results/probes/README.md) · [Input program](../../scripts/audit_observables.py)

## Does the choice of readout matter?

[Agarwal, Khare and Kumar, Appendix C](https://arxiv.org/pdf/2606.21790) use ridge regression with penalty one. Here the historical analysis standardized each feature on the full validation prefix, then selected the penalty internally with [RidgeCV](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.RidgeCV.html). The shorter substructure prefix also used that scaler. We first keep this scaling and change only the regression penalty. We then refit a new scaler and regression for each target length, keeping only validation and test rows passing the [overlap filters](../../docs/datasets.md). This also changes sample composition. The frozen classifier can still reflect earlier overlap and selection. There is no assumption of identical splits, axes or uncertainty estimates to the cited paper.

The table reports test $R^2=1-\sum_i(y_i-\hat y_i)^2/\sum_i(y_i-\bar y)^2$. The denominator uses the evaluated test mean. A negative value means greater squared error than that constant. The intercept control instead predicts the retained **validation** mean. The permutation control shuffles validation responses and refits the same readout. Each retained readout, including the controls, has a pointwise percentile interval over test jets. Readout coefficients and encoder weights are held fixed. Targets with different axes have different variances, so comparing their scores does not identify a superior representation. [Scoring code](../../src/collider_ml/evaluation/probe_check.py) · [Control tasks](https://arxiv.org/abs/1909.03368)

<!-- BEGIN readouts -->
On 2,000 Top and 2,000 QG test jets, the rank correlations between local and FastJet τ₃/τ₂ were 0.8796 and 0.5751. These observables are sensitive to the definition. Fixed-penalty and control readouts are available for 0 of 6 taggers.
<!-- END readouts -->

## Limits

Overlapping inputs before the sensitivity check, absent event IDs, fixed encoder weights and reuse of the validation split preclude a population-level interpretation. A shuffled target is a check on the regression procedure. It is not a random encoder or a causal intervention on what the classifier uses. The results cannot support a claim about all layers or generalization to real data. We retain all computed targets, including negative scores, without a significance threshold or cherry-picking a penalty. [Reproduction](../../docs/reproducibility.md#check-the-substructure-targets-and-linear-readouts)
