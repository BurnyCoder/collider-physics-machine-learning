# Do the linear probes measure the quantities claimed?

**Post hoc definition check.** A linear probe is a regression from a fixed representation to a property of the input jet. A high score means that a linear function can recover the property on these rows. This alone cannot establish that the classifier uses it. The [analysis plan](probe-check-plan.md) preceded the new calculations and followed the original [probe replay](released-weights.md). The classifier and its test comparisons remain frozen.

## Which axes define the substructure targets?

For each number of axes $N$, the observable $\tau_N$ is the transverse-momentum-weighted mean distance to the nearest axis, divided by the task radius. A small value means the particles lie close to those axes. The ratios $\tau_{21}$ and $\tau_{32}$ divide successive measurements, with denominators floored at $10^{-6}$ here. See [Thaler and Van Tilburg, §2](https://arxiv.org/pdf/1011.2268) and the [pinned library](https://pypi.org/project/fastjet/3.5.3.0/).

The [historical implementation](../../src/collider_ml/evaluation/diagnostics.py) uses pseudorapidity and five weighted Lloyd iterations. Its centroid update minimizes a sum of squared distances for fixed assignments. It need not minimize the first-power distance in the observable. The [reference implementation](../../scripts/fastjet_tau.cc) calls [FastJet contrib](https://fastjet.fr/contrib/) with exclusive $k_t$ axes, E-scheme recombination, no refinement and the normalized measure with angular exponent one. It uses rapidity and periodic azimuth. It also recomputes the distances from the returned axes and checks analytic examples. Axes and coordinates can both change.

<!-- BEGIN shapes -->
<!-- END shapes -->

The comparison is paired by jet on the original prefixes before overlap filtering. The columns give the mean absolute difference, maximum absolute difference and [Spearman rank correlation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html). A correlation rounded to unity can coexist with different numerical values. [Targets and digests](../../results/probes/README.md) · [Input program](../../scripts/audit_observables.py)

## Does the choice of readout matter?

[Agarwal, Khare and Kumar, Appendix C](https://arxiv.org/pdf/2606.21790) use ridge regression with penalty one. Here the historical analysis standardized each feature on the full validation prefix, then selected the penalty internally with [RidgeCV](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.RidgeCV.html). The shorter substructure prefix also used that scaler. We first keep this scaling and change only the regression penalty. We then refit a new scaler and regression for each target length, keeping only validation and test rows passing the [overlap filters](../../docs/datasets.md). This also changes sample composition. The frozen classifier can still reflect earlier overlap and selection. There is no assumption of identical splits, axes or uncertainty estimates to the cited paper.

The table reports test $R^2=1-\sum_i(y_i-\hat y_i)^2/\sum_i(y_i-\bar y)^2$. The denominator uses the evaluated test mean. A negative value means greater squared error than that constant. The intercept control instead predicts the retained **validation** mean. The permutation control shuffles validation responses and refits the same readout. Each retained readout, including the controls, has a pointwise percentile interval over test jets. Readout coefficients and encoder weights are held fixed. Targets with different axes have different variances, so comparing their scores does not identify a superior representation. [Scoring code](../../src/collider_ml/evaluation/probe_check.py) · [Control tasks](https://arxiv.org/abs/1909.03368)

<!-- BEGIN readouts -->
<!-- END readouts -->

## Limits

Overlapping inputs before the sensitivity check, absent event IDs, fixed encoder weights and reuse of the validation split preclude a population-level interpretation. A shuffled target is a check on the regression procedure. It is not a random encoder or a causal intervention on what the classifier uses. The results cannot support a claim about all layers or generalization to real data. We retain all computed targets, including negative scores, without a significance threshold or cherry-picking a penalty. [Reproduction](../../docs/reproducibility.md#check-the-substructure-targets-and-linear-readouts)
