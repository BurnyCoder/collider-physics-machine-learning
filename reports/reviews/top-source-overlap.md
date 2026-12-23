# Can distinct Top jets share part of their recorded momenta?

This sensitivity check goes beyond [exact whole-jet matches](../../docs/datasets.md). The [post hoc protocol](top-source-plan.md) was [committed before grouping](https://github.com/BurnyCoder/collider-physics-machine-learning/commit/694cf9f). Earlier benchmark results and the input overlap were already visible. The question is whether stricter exclusions change the comparisons of the existing Top checkpoints. No models were selected, updated or evaluated again. All scores below come from [saved logits](../../results/frozen/manifest.json).

<!-- BEGIN conclusion -->
Among the 396,909 remaining Top test jets, 5,597 more signal jets share their exact stored generator-level top four-momentum with an earlier row. The first occurrence was in training for 3,721, validation for 1,277 and test for 599. There are also 4,420 additional validation matches. The stricter filter leaves 391,312 test jets. The leading one and three particles gave the same groups as complete inputs. Shared truth momentum suggests possible dependence. It cannot identify an event with certainty. The networks never received these truth fields. Removing only signal jets also changes class balance. M2v3 keeps lower raw loss and higher AUC than B1 and B2 under every policy.
<!-- END conclusion -->

## What the keys can identify

[Kasieczka et al., section 2](https://arxiv.org/pdf/1902.09914) describe a leading jet per accepted event. Exact momentum equality can indicate reuse, shared inputs or finite detector precision. Neither a shared leading particle nor a shared truth four-vector proves that the underlying generated events were the same. Conversely, a related event need not have an equal recorded tuple. The [data record](https://zenodo.org/records/2603256) describes a split flag and top truth fields. It supplies no documented unique event ID for these checks.

The [source reader](../../scripts/audit_source_overlap.py) checks the schema, all file checksums and labels, and the original ordered digests of the constituent sets. File order is training, validation and test. All components are float32 in GeV. Signed zeros count as equal. Compute transverse momentum squared as $p_x^2+p_y^2$ in float64, sort in descending order, break ties by source order, and keep the first one or three four-vectors, including zero padding as needed. [Code and exact equality rules](../../src/collider_ml/evaluation/source_momenta.py) · [Stable sorting](https://numpy.org/doc/stable/reference/generated/numpy.argsort.html)

Use the recorded truth tuple with positive energy for signal jets only. Ineligible records are never grouped on this key. Excluding only signal jets can change the class mix and case difficulty. No model input contains these columns. The flag `ttv` indicates the split in the source files. A disagreement with source order below means the leading slots differ from the independently sorted positions. It does not imply a different jet.

<!-- BEGIN coverage -->
| Split | Class | Rows | File ttv | Nonzero tuple | Eligible truth | First differs | First three differ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | QCD | 605,523 | 0 | 0 | 0 | 0 | 0 |
| train | Top | 605,477 | 0 | 605,477 | 605,477 | 0 | 0 |
| val | QCD | 201,503 | 2 | 0 | 0 | 0 | 0 |
| val | Top | 201,497 | 2 | 201,497 | 201,497 | 0 | 0 |
| test | QCD | 201,914 | 1 | 0 | 0 | 0 | 0 |
| test | Top | 202,086 | 1 | 202,086 | 202,086 | 0 | 0 |
<!-- END coverage -->

## Which matches remain?

Each key has its own partition. Within a file count later rows sharing the key of any earlier row in that file. Between two files count rows in the later file matching any row in the earlier file. Those counts can overlap. “Extra” counts a row that passed the whole-jet filter but matches an earlier row under the indicated key. “Mixed” counts distinct keys represented in both classes in the combined sources.

<!-- BEGIN groups -->
| Key | Train repeats | Val repeats | Test repeats | Train → val | Train → test | Val → test | Extra train | Extra val | Extra test | Mixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole input | 7,363 | 814 | 795 | 4,692 | 4,727 | 1,569 | 0 | 0 | 0 | 0 |
| Signal truth | 9,285 | 1,060 | 1,018 | 6,129 | 6,069 | 2,071 | 5,655 | 4,420 | 5,597 | 0 |
| Leading three | 7,363 | 814 | 795 | 4,692 | 4,727 | 1,569 | 0 | 0 | 0 | 0 |
| Leading one | 7,363 | 814 | 795 | 4,692 | 4,727 | 1,569 | 0 | 0 | 0 | 0 |

Among eligible signal rows there were 983,428 distinct truth tuples. The largest group contained 2 rows. Splitting the additional truth matches by the file of first occurrence gives disjoint counts.

| Later file | First in training | First in validation | First in test |
| --- | ---: | ---: | ---: |
| train | 5,655 | 0 | 0 |
| val | 3,771 | 649 | 0 |
| test | 3,721 | 1,277 | 599 |
<!-- END groups -->

The policies below are cumulative. Start with the [existing whole-jet filter](../../results/_split_audit.json), then add signal truth, the leading three particles and the leading particle alone. Each key checks all earlier rows, including those already excluded. The whole-jet mask must match the earlier evaluation input by input. Extra exclusions in this table are totals relative to that mask.

<!-- BEGIN masks -->
| Filter in order | Extra train | Extra val | Extra test | QCD kept (test) | Top kept (test) | Test total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole input | 0 | 0 | 0 | 198,384 | 198,525 | 396,909 |
| + Signal truth | 5,655 | 4,420 | 5,597 | 198,384 | 192,928 | 391,312 |
| + Leading three | 5,655 | 4,420 | 5,597 | 198,384 | 192,928 | 391,312 |
| + Leading one | 5,655 | 4,420 | 5,597 | 198,384 | 192,928 | 391,312 |
<!-- END masks -->

## What changes in the model comparison?

Use the **same test rows for all five models** within each policy. All metrics are uncalibrated. Lower negative log likelihood (NLL) is better. Higher accuracy, ROC AUC, and background rejections R50 and R30 are better. The rejections retain the [historical half-count floor](../../src/collider_ml/evaluation/evidence.py). Comparisons with the earlier extension and local PFN use different training recipes. [Which model is which](../../README.md#what-changed-on-the-same-jets)

Subtract each comparator's log loss from M2v3's **on each jet** before calculating the [class-stratified standard error](ablation-plan.md). The normal 95% intervals are pointwise, conditional on fitted weights, exclusions and class counts. They assume independent jets within class. These intervals cannot diagnose hidden event dependence and omit seed, tuning and selection uncertainty. Other endpoints describe these samples only.

<!-- BEGIN comparisons -->
| Filter | Model | NLL ↓ | Accuracy ↑ | AUC ↑ | R50 ↑ | R30 ↑ | M2v3 − model NLL | SE | Conditional 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole input | M2v3 (ours) | 0.142878 | 94.290% | 0.987294 | 573.36 | 2390.17 | Reference | — | — |
| Whole input | B2 (prior, widened here) | 0.145928 | 94.166% | 0.986724 | 531.86 | 2306.79 | -0.003050 | 0.000206 | -0.003453 to -0.002647 |
| Whole input | B1 (prior) | 0.145385 | 94.172% | 0.986818 | 537.63 | 2180.04 | -0.002507 | 0.000203 | -0.002905 to -0.002109 |
| Whole input | M2v2 (ours, earlier) | 0.147123 | 94.189% | 0.986719 | 485.05 | 1983.84 | -0.004245 | 0.000243 | -0.004721 to -0.003768 |
| Whole input | C2 (prior, adapted here) | 0.204172 | 91.695% | 0.971697 | 94.51 | 301.50 | -0.061294 | 0.000579 | -0.062430 to -0.060159 |
| + Signal truth | M2v3 (ours) | 0.143280 | 94.269% | 0.987279 | 571.71 | 2390.17 | Reference | — | — |
| + Signal truth | B2 (prior, widened here) | 0.146301 | 94.145% | 0.986712 | 530.44 | 2306.79 | -0.003021 | 0.000207 | -0.003428 to -0.002614 |
| + Signal truth | B1 (prior) | 0.145756 | 94.154% | 0.986805 | 536.17 | 2180.04 | -0.002476 | 0.000205 | -0.002878 to -0.002074 |
| + Signal truth | M2v2 (ours, earlier) | 0.147586 | 94.167% | 0.986700 | 485.05 | 1964.20 | -0.004306 | 0.000246 | -0.004787 to -0.003825 |
| + Signal truth | C2 (prior, adapted here) | 0.204667 | 91.645% | 0.971683 | 94.24 | 301.04 | -0.061388 | 0.000585 | -0.062535 to -0.060241 |
| + Leading three | M2v3 (ours) | 0.143280 | 94.269% | 0.987279 | 571.71 | 2390.17 | Reference | — | — |
| + Leading three | B2 (prior, widened here) | 0.146301 | 94.145% | 0.986712 | 530.44 | 2306.79 | -0.003021 | 0.000207 | -0.003428 to -0.002614 |
| + Leading three | B1 (prior) | 0.145756 | 94.154% | 0.986805 | 536.17 | 2180.04 | -0.002476 | 0.000205 | -0.002878 to -0.002074 |
| + Leading three | M2v2 (ours, earlier) | 0.147586 | 94.167% | 0.986700 | 485.05 | 1964.20 | -0.004306 | 0.000246 | -0.004787 to -0.003825 |
| + Leading three | C2 (prior, adapted here) | 0.204667 | 91.645% | 0.971683 | 94.24 | 301.04 | -0.061388 | 0.000585 | -0.062535 to -0.060241 |
| + Leading one | M2v3 (ours) | 0.143280 | 94.269% | 0.987279 | 571.71 | 2390.17 | Reference | — | — |
| + Leading one | B2 (prior, widened here) | 0.146301 | 94.145% | 0.986712 | 530.44 | 2306.79 | -0.003021 | 0.000207 | -0.003428 to -0.002614 |
| + Leading one | B1 (prior) | 0.145756 | 94.154% | 0.986805 | 536.17 | 2180.04 | -0.002476 | 0.000205 | -0.002878 to -0.002074 |
| + Leading one | M2v2 (ours, earlier) | 0.147586 | 94.167% | 0.986700 | 485.05 | 1964.20 | -0.004306 | 0.000246 | -0.004787 to -0.003825 |
| + Leading one | C2 (prior, adapted here) | 0.204667 | 91.645% | 0.971683 | 94.24 | 301.04 | -0.061388 | 0.000585 | -0.062535 to -0.060241 |
<!-- END comparisons -->

**Independent verification.** The [second reader](../../scripts/verify_truth_groups.py) found the same first matching row for every signal truth tuple using Python dictionaries in file order. It reads the original files again and does not use NumPy's grouping implementation. It also reproduces the scores and uncertainty from the original two-column logits using [log softmax](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_softmax.html), [ROC AUC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html), [scikit-learn ROC points](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html) and [within-class standard errors](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.sem.html). The source files and prediction archives are shared between the two calculations.

## Reproduction and limits

[Group distances](../../results/frozen/top_source_groups.npz) · [Machine-readable analysis](../../results/_source_overlap.json) · [Recomputation](../../src/collider_ml/evaluation/source_records.py) · [Regression tests](../../tests/test_source_momenta.py) · [Commands](../../docs/reproducibility.md#check-partial-top-input-matches)

The checks probe a particular source of possible sample dependence. They do not reconstruct every simulation history or undo the exposure of training and model selection to duplicate inputs. Use documented [event-level groups](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data) and a fresh evaluation sample for a confirmatory comparison.
