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
On 2,000 Top and 2,000 QG test jets, the rank correlations between local and FastJet τ₃/τ₂ were 0.8796 and 0.5751. These observables are sensitive to the definition. Fixed-penalty and control readouts are available for 6 of 6 taggers.

After excluding repeated jets and matches to earlier splits, a ridge regression on M2v3 features gave test R² 0.9785 for mass (9,839 jets). For τ₃/τ₂ (1,987 jets), R² was 0.5897 using local axes and 0.6152 using exclusive kₜ axes in FastJet. For this last target, permuting validation targets gave -0.0347 and predicting their mean gave -0.0007. Negative R² means greater squared error than predicting the test mean. The two definitions have different target variances. Recovering a property from features cannot establish that it drives classification.

The first two score columns share the original samples and scaler. The remaining columns use the retained rows and target-specific scaler. Brackets give 95% intervals from 2,000 common test resamples per length at seed 42. The control permutation seed is 20261222. A dash means no historical fit. In rows marked kt, the target uses [exclusive axes](../../scripts/fastjet_tau.cc).

### M2v3

[Readout record](../../results/probes/M2v3.json) · [Frozen matrices](../../results/probes/M2v3.npz) · [Predictions](../../results/probes/M2v3-predictions.npz)

| Target | Kept val/test | RidgeCV | Penalty 1 | Retained | Permuted | Intercept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| jet_mass | 9,872/9,839 | 0.9785 | 0.9784 | 0.9785 [0.9773, 0.9796] | 0.0245 [0.0211, 0.0280] | -0.0001 [-0.0008, -1.69e-07] |
| jet_pt | 9,872/9,839 | 0.1701 | 0.1697 | 0.1705 [0.1563, 0.1843] | -0.0167 [-0.0206, -0.0129] | -0.0003 [-0.0015, -1.92e-06] |
| jet_eta | 9,872/9,839 | 0.2054 | 0.2039 | 0.2038 [0.1891, 0.2177] | -0.0061 [-0.0099, -0.0028] | -3.58e-06 [-0.0006, -1.43e-07] |
| multiplicity | 9,872/9,839 | 0.9442 | 0.9440 | 0.9442 [0.9419, 0.9465] | 0.0304 [0.0267, 0.0338] | -0.0001 [-0.0008, -2.73e-07] |
| tau1 | 1,952/1,987 | 0.9597 | 0.9592 | 0.9591 [0.9547, 0.9629] | -0.0965 [-0.1147, -0.0792] | -0.0010 [-0.0058, -5.69e-06] |
| tau2 | 1,952/1,987 | 0.9051 | 0.9029 | 0.9026 [0.8923, 0.9118] | -0.0655 [-0.0843, -0.0484] | -0.0011 [-0.0062, -6.96e-06] |
| tau3 | 1,952/1,987 | 0.8537 | 0.8513 | 0.8522 [0.8366, 0.8662] | -0.0300 [-0.0506, -0.0115] | -0.0011 [-0.0063, -4.68e-06] |
| tau21 | 1,952/1,987 | 0.5629 | 0.5629 | 0.5603 [0.5307, 0.5891] | -0.0262 [-0.0430, -0.0102] | -1.69e-05 [-0.0026, -5.90e-07] |
| tau32 | 1,952/1,987 | 0.5933 | 0.5932 | 0.5897 [0.5565, 0.6198] | -0.0184 [-0.0391, -0.0004] | -0.0001 [-0.0031, -7.27e-07] |
| kt_tau1 | 1,952/1,987 | — | — | 0.9590 [0.9545, 0.9628] | -0.0964 [-0.1147, -0.0791] | -0.0011 [-0.0058, -5.53e-06] |
| kt_tau2 | 1,952/1,987 | — | — | 0.9114 [0.9024, 0.9197] | -0.0679 [-0.0873, -0.0507] | -0.0006 [-0.0051, -2.42e-06] |
| kt_tau3 | 1,952/1,987 | — | — | 0.8656 [0.8519, 0.8788] | -0.0377 [-0.0589, -0.0182] | -0.0006 [-0.0049, -1.28e-06] |
| kt_tau21 | 1,952/1,987 | — | — | 0.5796 [0.5485, 0.6086] | -0.0197 [-0.0378, -0.0036] | -0.0001 [-0.0032, -5.15e-07] |
| kt_tau32 | 1,952/1,987 | — | — | 0.6152 [0.5871, 0.6408] | -0.0347 [-0.0548, -0.0157] | -0.0007 [-0.0052, -2.12e-06] |

### B2

[Readout record](../../results/probes/B2.json) · [Frozen matrices](../../results/probes/B2.npz) · [Predictions](../../results/probes/B2-predictions.npz)

| Target | Kept val/test | RidgeCV | Penalty 1 | Retained | Permuted | Intercept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| jet_mass | 9,872/9,839 | 0.9750 | 0.9748 | 0.9748 [0.9735, 0.9761] | 0.0249 [0.0209, 0.0285] | -0.0001 [-0.0008, -1.69e-07] |
| jet_pt | 9,872/9,839 | 0.1529 | 0.1529 | 0.1531 [0.1401, 0.1650] | -0.0169 [-0.0207, -0.0134] | -0.0003 [-0.0015, -1.92e-06] |
| jet_eta | 9,872/9,839 | 0.1438 | 0.1443 | 0.1427 [0.1286, 0.1559] | -0.0232 [-0.0269, -0.0198] | -3.58e-06 [-0.0006, -1.43e-07] |
| multiplicity | 9,872/9,839 | 0.9493 | 0.9489 | 0.9491 [0.9469, 0.9512] | 0.0328 [0.0287, 0.0367] | -0.0001 [-0.0008, -2.73e-07] |
| tau1 | 1,952/1,987 | 0.9608 | 0.9599 | 0.9599 [0.9560, 0.9635] | -0.1308 [-0.1500, -0.1124] | -0.0010 [-0.0058, -5.69e-06] |
| tau2 | 1,952/1,987 | 0.9014 | 0.8993 | 0.8997 [0.8902, 0.9084] | -0.0860 [-0.1065, -0.0672] | -0.0011 [-0.0062, -6.96e-06] |
| tau3 | 1,952/1,987 | 0.8281 | 0.8282 | 0.8294 [0.8142, 0.8429] | -0.0624 [-0.0819, -0.0437] | -0.0011 [-0.0063, -4.68e-06] |
| tau21 | 1,952/1,987 | 0.5725 | 0.5721 | 0.5713 [0.5397, 0.6012] | -0.0411 [-0.0603, -0.0223] | -1.69e-05 [-0.0026, -5.90e-07] |
| tau32 | 1,952/1,987 | 0.6131 | 0.6131 | 0.6107 [0.5781, 0.6398] | 0.0330 [0.0156, 0.0483] | -0.0001 [-0.0031, -7.27e-07] |
| kt_tau1 | 1,952/1,987 | — | — | 0.9598 [0.9558, 0.9634] | -0.1308 [-0.1500, -0.1124] | -0.0011 [-0.0058, -5.53e-06] |
| kt_tau2 | 1,952/1,987 | — | — | 0.9100 [0.9016, 0.9177] | -0.0918 [-0.1115, -0.0736] | -0.0006 [-0.0051, -2.42e-06] |
| kt_tau3 | 1,952/1,987 | — | — | 0.8464 [0.8329, 0.8590] | -0.0689 [-0.0879, -0.0511] | -0.0006 [-0.0049, -1.28e-06] |
| kt_tau21 | 1,952/1,987 | — | — | 0.5890 [0.5554, 0.6190] | -0.0337 [-0.0528, -0.0147] | -0.0001 [-0.0032, -5.15e-07] |
| kt_tau32 | 1,952/1,987 | — | — | 0.6460 [0.6209, 0.6704] | 0.0072 [-0.0114, 0.0250] | -0.0007 [-0.0052, -2.12e-06] |

### B1

[Readout record](../../results/probes/B1.json) · [Frozen matrices](../../results/probes/B1.npz) · [Predictions](../../results/probes/B1-predictions.npz)

| Target | Kept val/test | RidgeCV | Penalty 1 | Retained | Permuted | Intercept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| jet_mass | 9,872/9,839 | 0.9669 | 0.9668 | 0.9669 [0.9648, 0.9688] | 0.0200 [0.0163, 0.0236] | -0.0001 [-0.0008, -1.69e-07] |
| jet_pt | 9,872/9,839 | 0.1474 | 0.1464 | 0.1462 [0.1336, 0.1586] | -0.0195 [-0.0234, -0.0157] | -0.0003 [-0.0015, -1.92e-06] |
| jet_eta | 9,872/9,839 | 0.1101 | 0.1094 | 0.1098 [0.0972, 0.1225] | -0.0081 [-0.0122, -0.0044] | -3.58e-06 [-0.0006, -1.43e-07] |
| multiplicity | 9,872/9,839 | 0.9421 | 0.9417 | 0.9421 [0.9397, 0.9444] | 0.0315 [0.0279, 0.0349] | -0.0001 [-0.0008, -2.73e-07] |
| tau1 | 1,952/1,987 | 0.9565 | 0.9554 | 0.9555 [0.9510, 0.9596] | -0.1142 [-0.1310, -0.0989] | -0.0010 [-0.0058, -5.69e-06] |
| tau2 | 1,952/1,987 | 0.8863 | 0.8852 | 0.8854 [0.8745, 0.8949] | -0.0611 [-0.0804, -0.0444] | -0.0011 [-0.0062, -6.96e-06] |
| tau3 | 1,952/1,987 | 0.8454 | 0.8423 | 0.8432 [0.8289, 0.8562] | -0.0261 [-0.0429, -0.0094] | -0.0011 [-0.0063, -4.68e-06] |
| tau21 | 1,952/1,987 | 0.5877 | 0.5879 | 0.5872 [0.5583, 0.6149] | -0.0181 [-0.0354, -0.0015] | -1.69e-05 [-0.0026, -5.90e-07] |
| tau32 | 1,952/1,987 | 0.6184 | 0.6177 | 0.6167 [0.5847, 0.6455] | 0.0455 [0.0270, 0.0633] | -0.0001 [-0.0031, -7.27e-07] |
| kt_tau1 | 1,952/1,987 | — | — | 0.9554 [0.9510, 0.9596] | -0.1143 [-0.1311, -0.0990] | -0.0011 [-0.0058, -5.53e-06] |
| kt_tau2 | 1,952/1,987 | — | — | 0.8906 [0.8803, 0.9003] | -0.0673 [-0.0846, -0.0520] | -0.0006 [-0.0051, -2.42e-06] |
| kt_tau3 | 1,952/1,987 | — | — | 0.8544 [0.8417, 0.8657] | -0.0381 [-0.0549, -0.0218] | -0.0006 [-0.0049, -1.28e-06] |
| kt_tau21 | 1,952/1,987 | — | — | 0.6057 [0.5761, 0.6336] | -0.0059 [-0.0230, 0.0101] | -0.0001 [-0.0032, -5.15e-07] |
| kt_tau32 | 1,952/1,987 | — | — | 0.6395 [0.6143, 0.6639] | 0.0223 [0.0040, 0.0401] | -0.0007 [-0.0052, -2.12e-06] |

### M2v2

[Readout record](../../results/probes/M2v2.json) · [Frozen matrices](../../results/probes/M2v2.npz) · [Predictions](../../results/probes/M2v2-predictions.npz)

| Target | Kept val/test | RidgeCV | Penalty 1 | Retained | Permuted | Intercept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| jet_mass | 9,872/9,839 | 0.9214 | 0.9213 | 0.9214 [0.9179, 0.9249] | 0.0129 [0.0090, 0.0167] | -0.0001 [-0.0008, -1.69e-07] |
| jet_pt | 9,872/9,839 | 0.0566 | 0.0563 | 0.0558 [0.0458, 0.0652] | -0.0083 [-0.0123, -0.0045] | -0.0003 [-0.0015, -1.92e-06] |
| jet_eta | 9,872/9,839 | 0.0016 | -0.0019 | -0.0017 [-0.0081, 0.0044] | -0.0090 [-0.0130, -0.0051] | -3.58e-06 [-0.0006, -1.43e-07] |
| multiplicity | 9,872/9,839 | 0.8056 | 0.8054 | 0.8059 [0.7983, 0.8129] | 0.0182 [0.0144, 0.0220] | -0.0001 [-0.0008, -2.73e-07] |
| tau1 | 1,952/1,987 | 0.9024 | 0.9017 | 0.9015 [0.8919, 0.9106] | -0.1226 [-0.1460, -0.1000] | -0.0010 [-0.0058, -5.69e-06] |
| tau2 | 1,952/1,987 | 0.8214 | 0.8214 | 0.8216 [0.8082, 0.8346] | -0.0783 [-0.0994, -0.0590] | -0.0011 [-0.0062, -6.96e-06] |
| tau3 | 1,952/1,987 | 0.7138 | 0.7138 | 0.7162 [0.6956, 0.7373] | -0.0463 [-0.0687, -0.0248] | -0.0011 [-0.0063, -4.68e-06] |
| tau21 | 1,952/1,987 | 0.3874 | 0.3874 | 0.3867 [0.3515, 0.4194] | -0.0421 [-0.0624, -0.0227] | -1.69e-05 [-0.0026, -5.90e-07] |
| tau32 | 1,952/1,987 | 0.5458 | 0.5427 | 0.5417 [0.5070, 0.5724] | -0.0020 [-0.0232, 0.0175] | -0.0001 [-0.0031, -7.27e-07] |
| kt_tau1 | 1,952/1,987 | — | — | 0.9014 [0.8917, 0.9104] | -0.1228 [-0.1463, -0.1002] | -0.0011 [-0.0058, -5.53e-06] |
| kt_tau2 | 1,952/1,987 | — | — | 0.8255 [0.8107, 0.8399] | -0.0804 [-0.1016, -0.0608] | -0.0006 [-0.0051, -2.42e-06] |
| kt_tau3 | 1,952/1,987 | — | — | 0.7310 [0.7116, 0.7512] | -0.0638 [-0.0868, -0.0417] | -0.0006 [-0.0049, -1.28e-06] |
| kt_tau21 | 1,952/1,987 | — | — | 0.4094 [0.3735, 0.4426] | -0.0305 [-0.0492, -0.0123] | -0.0001 [-0.0032, -5.15e-07] |
| kt_tau32 | 1,952/1,987 | — | — | 0.5745 [0.5439, 0.6009] | -0.0250 [-0.0448, -0.0069] | -0.0007 [-0.0052, -2.12e-06] |

### C2

[Readout record](../../results/probes/C2.json) · [Frozen matrices](../../results/probes/C2.npz) · [Predictions](../../results/probes/C2-predictions.npz)

| Target | Kept val/test | RidgeCV | Penalty 1 | Retained | Permuted | Intercept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| jet_mass | 9,872/9,839 | 0.9685 | 0.9681 | 0.9681 [0.9668, 0.9693] | 0.0228 [0.0192, 0.0265] | -0.0001 [-0.0008, -1.69e-07] |
| jet_pt | 9,872/9,839 | 0.0708 | 0.0699 | 0.0695 [0.0595, 0.0798] | -0.0056 [-0.0084, -0.0031] | -0.0003 [-0.0015, -1.92e-06] |
| jet_eta | 9,872/9,839 | 0.0003 | -0.0073 | -0.0076 [-0.0115, -0.0040] | -0.0051 [-0.0082, -0.0023] | -3.58e-06 [-0.0006, -1.43e-07] |
| multiplicity | 9,872/9,839 | 0.8925 | 0.8910 | 0.8909 [0.8864, 0.8954] | 0.0326 [0.0288, 0.0360] | -0.0001 [-0.0008, -2.73e-07] |
| tau1 | 1,952/1,987 | 0.9706 | 0.9693 | 0.9691 [0.9647, 0.9727] | -0.0999 [-0.1155, -0.0866] | -0.0010 [-0.0058, -5.69e-06] |
| tau2 | 1,952/1,987 | 0.7984 | 0.7983 | 0.8002 [0.7814, 0.8169] | -0.0729 [-0.0897, -0.0577] | -0.0011 [-0.0062, -6.96e-06] |
| tau3 | 1,952/1,987 | 0.7276 | 0.7269 | 0.7268 [0.7010, 0.7482] | -0.0513 [-0.0695, -0.0343] | -0.0011 [-0.0063, -4.68e-06] |
| tau21 | 1,952/1,987 | 0.3476 | 0.3411 | 0.3398 [0.3052, 0.3740] | -0.0079 [-0.0250, 0.0072] | -1.69e-05 [-0.0026, -5.90e-07] |
| tau32 | 1,952/1,987 | 0.4083 | 0.4091 | 0.4055 [0.3679, 0.4395] | 0.0076 [-0.0044, 0.0175] | -0.0001 [-0.0031, -7.27e-07] |
| kt_tau1 | 1,952/1,987 | — | — | 0.9690 [0.9646, 0.9726] | -0.0997 [-0.1153, -0.0864] | -0.0011 [-0.0058, -5.53e-06] |
| kt_tau2 | 1,952/1,987 | — | — | 0.8164 [0.7992, 0.8316] | -0.0891 [-0.1053, -0.0746] | -0.0006 [-0.0051, -2.42e-06] |
| kt_tau3 | 1,952/1,987 | — | — | 0.7511 [0.7286, 0.7702] | -0.0701 [-0.0895, -0.0523] | -0.0006 [-0.0049, -1.28e-06] |
| kt_tau21 | 1,952/1,987 | — | — | 0.3724 [0.3370, 0.4066] | 0.0010 [-0.0181, 0.0182] | -0.0001 [-0.0032, -5.15e-07] |
| kt_tau32 | 1,952/1,987 | — | — | 0.4506 [0.4175, 0.4785] | -0.0095 [-0.0213, 0.0005] | -0.0007 [-0.0052, -2.12e-06] |

### M4a

[Readout record](../../results/probes/M4a.json) · [Frozen matrices](../../results/probes/M4a.npz) · [Predictions](../../results/probes/M4a-predictions.npz)

| Target | Kept val/test | RidgeCV | Penalty 1 | Retained | Permuted | Intercept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| jet_mass | 10,000/10,000 | 0.8896 | 0.8896 | 0.8896 [0.8851, 0.8941] | -0.0184 [-0.0227, -0.0146] | -0.0001 [-0.0010, -3.41e-07] |
| jet_pt | 10,000/10,000 | 0.0101 | 0.0096 | 0.0096 [0.0033, 0.0157] | -0.0102 [-0.0145, -0.0061] | -0.0002 [-0.0012, -1.37e-06] |
| jet_eta | 10,000/10,000 | 0.3718 | 0.3720 | 0.3720 [0.3576, 0.3864] | -0.0263 [-0.0307, -0.0225] | -0.0020 [-0.0040, -0.0006] |
| multiplicity | 10,000/10,000 | 0.9398 | 0.9398 | 0.9398 [0.9376, 0.9420] | -0.0191 [-0.0232, -0.0154] | -0.0004 [-0.0016, -4.33e-06] |
| tau1 | 2,000/2,000 | 0.8657 | 0.8658 | 0.8658 [0.8525, 0.8769] | 0.0319 [0.0159, 0.0476] | -0.0003 [-0.0035, -8.69e-07] |
| tau2 | 2,000/2,000 | 0.8087 | 0.8087 | 0.8087 [0.7839, 0.8301] | 0.0015 [-0.0181, 0.0210] | -0.0001 [-0.0027, -5.27e-07] |
| tau3 | 2,000/2,000 | 0.8811 | 0.8806 | 0.8806 [0.8688, 0.8912] | 0.0305 [0.0129, 0.0480] | -2.85e-06 [-0.0023, -4.96e-07] |
| tau21 | 2,000/2,000 | 0.6950 | 0.6952 | 0.6952 [0.6674, 0.7191] | -0.0297 [-0.0547, -0.0080] | -0.0001 [-0.0028, -6.60e-07] |
| tau32 | 2,000/2,000 | 0.2227 | 0.2279 | 0.2279 [0.1886, 0.2656] | -0.0598 [-0.0819, -0.0391] | -0.0017 [-0.0071, -2.31e-05] |
| kt_tau1 | 2,000/2,000 | — | — | 0.8658 [0.8524, 0.8769] | 0.0319 [0.0159, 0.0476] | -0.0003 [-0.0035, -9.37e-07] |
| kt_tau2 | 2,000/2,000 | — | — | 0.8078 [0.7843, 0.8285] | 0.0050 [-0.0141, 0.0241] | -1.40e-05 [-0.0024, -4.38e-07] |
| kt_tau3 | 2,000/2,000 | — | — | 0.8711 [0.8569, 0.8841] | 0.0430 [0.0251, 0.0606] | -4.19e-05 [-0.0027, -4.42e-07] |
| kt_tau21 | 2,000/2,000 | — | — | 0.6787 [0.6536, 0.7019] | -0.0048 [-0.0274, 0.0141] | -0.0005 [-0.0043, -1.15e-06] |
| kt_tau32 | 2,000/2,000 | — | — | 0.2096 [0.1695, 0.2468] | -0.0809 [-0.1037, -0.0605] | -9.47e-06 [-0.0023, -6.12e-07] |
<!-- END readouts -->

## Limits

Overlapping inputs before the sensitivity check, absent event IDs, fixed encoder weights and reuse of the validation split preclude a population-level interpretation. A shuffled target is a check on the regression procedure. It is not a random encoder or a causal intervention on what the classifier uses. The results cannot support a claim about all layers or generalization to real data. We retain all computed targets, including negative scores, without a significance threshold or cherry-picking a penalty. [Reproduction](../../docs/reproducibility.md#check-the-substructure-targets-and-linear-readouts)
