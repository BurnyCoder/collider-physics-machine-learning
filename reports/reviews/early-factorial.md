# Can we isolate the contributions during early training?

**Post hoc experiment.** The [fixed plan](early-factorial-plan.md) was [committed before this training](https://github.com/BurnyCoder/collider-physics-machine-learning/commit/f268364). The earlier scores and screens were known. This separate experiment leaves [the original decision criteria](../preregistration.md) intact. A model can rely on a path after optimization even if another architecture could have learned a substitute. See the [fixed-weight edits](ablations.md) for the first question.

<!-- BEGIN status -->
**Early Top training.** 32/32 fits at 2,500 updates, 8 complete seed blocks. The design varies two components during training. The endpoint is validation loss in nats per jet. Lower is better. Our coupling (−0.002928 mean, 7/8 negative among non-ties, Holm p = 0.1406) — direction unresolved. Our pair bias (+0.001666 mean, 1/8 negative among non-ties, Holm p = 0.1406) — direction unresolved, and the mean contradicts the predicted reduction. Interaction (−0.004325 mean, 8/8 negative among non-ties, Holm p = 0.02344) — negative interaction. No mean changes sign on the stricter panel. This does not establish equivalence. The sign tests address consistency across seeds on fixed data. These short fits cannot establish a gain after full training or settle the original hypotheses.

![Early training and all observed cell losses](../../assets/figures/early_top.png)

[Model archive](https://huggingface.co/BurnyCoder/collider-ml-top-early-factorial) · [Computed contrasts](../../results/early_top/analysis.json) · [Stricter subset](../../results/early_top/truth_sensitivity.json)
<!-- END status -->

## Training and assessment

We compare a [full factorial design](https://www.itl.nist.gov/div898/handbook/pri/section3/pri3331.htm) on one development panel. Each seed fixes an initialization and training order. All four settings use the [M2v3 architecture](../../configs/t1_m2_c3_top_muon_reg.yaml) and [the same training code](../../src/collider_ml/training/factorial_fit.py). Keeping width, dropout, clipping and weight decay fixed lets us change two components without changing the optimization schedule or tensor layout. The [training code](../../src/collider_ml/models/coupled_slim.py) applies the first digit to the two added projections together and the second to the extra attention bias. A zero multiplier removes its forward contribution and data gradient. The computation and number of allocated parameters stay similar. Effective capacity still differs.

<!-- BEGIN recipe -->
Take the first copy of each distinct training jet (1,203,637 eligible). Draw 320,000 without replacement by seed. The assessment starts at or above row 102,400, ends at 134,761 and keeps 32,000 jets (15,650 QCD and 16,350 top) after removing training matches and later copies. We checked membership before and after the particle cap, with exact and rounded unordered momenta. This cannot exclude related events with different constituents.

Use the original M2v3 settings with 32 jets per microbatch, 4 microbatches per update, 1,000 warm-up steps and the first 2,500 updates of the 100,000-step schedule. The base rates are 0.0005 for split Muon and 0.0003 for auxiliary AdamW. Dropout is 0.05 and clipping uses norm 1.0. Keep the exact permutation order without sorting training microbatches. The loss is cross-entropy against the original labels. One validation measurement at the fixed endpoint. No calibration or test assessment.
<!-- END recipe -->

The [four definitions of repeated momenta](../../results/early_top/README.md) give the same membership. The common panel lies beyond the original prefixes used for checkpoint selection and beyond both panels of the [shuffled-label follow-up](validation-controls.md). Earlier calibration and other analyses used validation data. No claim of an untouched sample is justified. Restrict conclusions to simulated Top jets at this budget. The paper's historical early screen used different recipes and selection rules.

## Results by training order

Raw NLL is mean negative log likelihood, the log loss of the true simulation class without a fitted temperature. Accuracy uses top minus QCD logit at least zero. AUC measures ranking, counting ties as half a success. R50 and R30 are the inverse QCD acceptance at the indicated top efficiencies, with interpolation within ties and a half-count floor as [implemented](../../src/collider_ml/evaluation/evidence.py). Only raw loss enters the factorial tests. In the first table CP is the two-digit treatment assignment. Each completed loss links to the model's training record and matched examples. All estimates use the same jets.

<!-- BEGIN matrix -->
| Cell | Seed | CP | Enabled | Raw NLL | Accuracy | AUC | R50 | R30 | Source |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1491883002 | 11 | Both | [0.175161](../experiments/top_early_1491883002_11/experiment.md) | 0.927687 | 0.980491 | 205.92 | 745.24 | [Record](../../results/early_top/cell-01.json) · [Logits](../../results/early_top/cell-01.npz) |
| 2 | 1491883002 | 00 | Neither | [0.175074](../experiments/top_early_1491883002_00/experiment.md) | 0.928000 | 0.980504 | 190.85 | 680.43 | [Record](../../results/early_top/cell-02.json) · [Logits](../../results/early_top/cell-02.npz) |
| 3 | 1491883002 | 10 | Coupling only | [0.176587](../experiments/top_early_1491883002_10/experiment.md) | 0.928344 | 0.979933 | 188.55 | 521.67 | [Record](../../results/early_top/cell-03.json) · [Logits](../../results/early_top/cell-03.npz) |
| 4 | 1491883002 | 01 | Pair bias only | [0.177830](../experiments/top_early_1491883002_01/experiment.md) | 0.927906 | 0.979657 | 159.69 | 504.84 | [Record](../../results/early_top/cell-04.json) · [Logits](../../results/early_top/cell-04.npz) |
| 5 | 1592698377 | 00 | Neither | [0.181666](../experiments/top_early_1592698377_00/experiment.md) | 0.927719 | 0.980846 | 200.64 | 680.43 | [Record](../../results/early_top/cell-05.json) · [Logits](../../results/early_top/cell-05.npz) |
| 6 | 1592698377 | 10 | Coupling only | [0.179425](../experiments/top_early_1592698377_10/experiment.md) | 0.928250 | 0.980689 | 217.36 | 601.92 | [Record](../../results/early_top/cell-06.json) · [Logits](../../results/early_top/cell-06.npz) |
| 7 | 1592698377 | 01 | Pair bias only | [0.179012](../experiments/top_early_1592698377_01/experiment.md) | 0.927813 | 0.980586 | 211.49 | 680.43 | [Record](../../results/early_top/cell-07.json) · [Logits](../../results/early_top/cell-07.npz) |
| 8 | 1592698377 | 11 | Both | [0.173259](../experiments/top_early_1592698377_11/experiment.md) | 0.931844 | 0.981270 | 217.36 | 601.92 | [Record](../../results/early_top/cell-08.json) · [Logits](../../results/early_top/cell-08.npz) |
| 9 | 15324323 | 10 | Coupling only | [0.186511](../experiments/top_early_15324323_10/experiment.md) | 0.927375 | 0.979151 | 170.11 | 447.14 | [Record](../../results/early_top/cell-09.json) · [Logits](../../results/early_top/cell-09.npz) |
| 10 | 15324323 | 01 | Pair bias only | [0.188807](../experiments/top_early_15324323_01/experiment.md) | 0.924844 | 0.977225 | 142.27 | 411.84 | [Record](../../results/early_top/cell-10.json) · [Logits](../../results/early_top/cell-10.npz) |
| 11 | 15324323 | 11 | Both | [0.185734](../experiments/top_early_15324323_11/experiment.md) | 0.926094 | 0.979075 | 163.02 | 521.67 | [Record](../../results/early_top/cell-11.json) · [Logits](../../results/early_top/cell-11.npz) |
| 12 | 15324323 | 00 | Neither | [0.182774](../experiments/top_early_15324323_00/experiment.md) | 0.927031 | 0.980651 | 226.81 | 745.24 | [Record](../../results/early_top/cell-12.json) · [Logits](../../results/early_top/cell-12.npz) |
| 13 | 2147167773 | 01 | Pair bias only | [0.177749](../experiments/top_early_2147167773_01/experiment.md) | 0.928156 | 0.979746 | 205.92 | 539.66 | [Record](../../results/early_top/cell-13.json) · [Logits](../../results/early_top/cell-13.npz) |
| 14 | 2147167773 | 11 | Both | [0.175214](../experiments/top_early_2147167773_11/experiment.md) | 0.929531 | 0.980529 | 198.10 | 626.00 | [Record](../../results/early_top/cell-14.json) · [Logits](../../results/early_top/cell-14.npz) |
| 15 | 2147167773 | 00 | Neither | [0.173682](../experiments/top_early_2147167773_00/experiment.md) | 0.930219 | 0.980242 | 198.10 | 601.92 | [Record](../../results/early_top/cell-15.json) · [Logits](../../results/early_top/cell-15.npz) |
| 16 | 2147167773 | 10 | Coupling only | [0.172432](../experiments/top_early_2147167773_10/experiment.md) | 0.930656 | 0.981369 | 214.38 | 601.92 | [Record](../../results/early_top/cell-16.json) · [Logits](../../results/early_top/cell-16.npz) |
| 17 | 1403467358 | 11 | Both | [0.176364](../experiments/top_early_1403467358_11/experiment.md) | 0.929312 | 0.981299 | 230.15 | 601.92 | [Record](../../results/early_top/cell-17.json) · [Logits](../../results/early_top/cell-17.npz) |
| 18 | 1403467358 | 00 | Neither | [0.178399](../experiments/top_early_1403467358_00/experiment.md) | 0.927719 | 0.979634 | 211.49 | 652.08 | [Record](../../results/early_top/cell-18.json) · [Logits](../../results/early_top/cell-18.npz) |
| 19 | 1403467358 | 10 | Coupling only | [0.176254](../experiments/top_early_1403467358_10/experiment.md) | 0.928906 | 0.981185 | 223.57 | 601.92 | [Record](../../results/early_top/cell-19.json) · [Logits](../../results/early_top/cell-19.npz) |
| 20 | 1403467358 | 01 | Pair bias only | [0.178686](../experiments/top_early_1403467358_01/experiment.md) | 0.927656 | 0.979990 | 223.57 | 579.63 | [Record](../../results/early_top/cell-20.json) · [Logits](../../results/early_top/cell-20.npz) |
| 21 | 1785332468 | 00 | Neither | [0.174894](../experiments/top_early_1785332468_00/experiment.md) | 0.929500 | 0.980157 | 193.21 | 504.84 | [Record](../../results/early_top/cell-21.json) · [Logits](../../results/early_top/cell-21.npz) |
| 22 | 1785332468 | 10 | Coupling only | [0.175624](../experiments/top_early_1785332468_10/experiment.md) | 0.928969 | 0.980147 | 200.64 | 626.00 | [Record](../../results/early_top/cell-22.json) · [Logits](../../results/early_top/cell-22.npz) |
| 23 | 1785332468 | 01 | Pair bias only | [0.178626](../experiments/top_early_1785332468_01/experiment.md) | 0.927469 | 0.980929 | 200.64 | 680.43 | [Record](../../results/early_top/cell-23.json) · [Logits](../../results/early_top/cell-23.npz) |
| 24 | 1785332468 | 11 | Both | [0.175290](../experiments/top_early_1785332468_11/experiment.md) | 0.929500 | 0.980239 | 184.12 | 680.43 | [Record](../../results/early_top/cell-24.json) · [Logits](../../results/early_top/cell-24.npz) |
| 25 | 1121982622 | 10 | Coupling only | [0.171832](../experiments/top_early_1121982622_10/experiment.md) | 0.930250 | 0.980774 | 217.36 | 558.93 | [Record](../../results/early_top/cell-25.json) · [Logits](../../results/early_top/cell-25.npz) |
| 26 | 1121982622 | 01 | Pair bias only | [0.184685](../experiments/top_early_1121982622_01/experiment.md) | 0.927875 | 0.978212 | 150.48 | 422.97 | [Record](../../results/early_top/cell-26.json) · [Logits](../../results/early_top/cell-26.npz) |
| 27 | 1121982622 | 11 | Both | [0.174464](../experiments/top_early_1121982622_11/experiment.md) | 0.929594 | 0.980220 | 208.67 | 680.43 | [Record](../../results/early_top/cell-27.json) · [Logits](../../results/early_top/cell-27.npz) |
| 28 | 1121982622 | 00 | Neither | [0.175360](../experiments/top_early_1121982622_00/experiment.md) | 0.929094 | 0.980041 | 179.89 | 504.84 | [Record](../../results/early_top/cell-28.json) · [Logits](../../results/early_top/cell-28.npz) |
| 29 | 1285844343 | 01 | Pair bias only | [0.182299](../experiments/top_early_1285844343_01/experiment.md) | 0.926063 | 0.979294 | 193.21 | 579.63 | [Record](../../results/early_top/cell-29.json) · [Logits](../../results/early_top/cell-29.npz) |
| 30 | 1285844343 | 11 | Both | [0.171490](../experiments/top_early_1285844343_11/experiment.md) | 0.931187 | 0.980940 | 205.92 | 626.00 | [Record](../../results/early_top/cell-30.json) · [Logits](../../results/early_top/cell-30.npz) |
| 31 | 1285844343 | 00 | Neither | [0.175220](../experiments/top_early_1285844343_00/experiment.md) | 0.929156 | 0.980706 | 217.36 | 626.00 | [Record](../../results/early_top/cell-31.json) · [Logits](../../results/early_top/cell-31.npz) |
| 32 | 1285844343 | 10 | Coupling only | [0.172281](../experiments/top_early_1285844343_10/experiment.md) | 0.930688 | 0.980817 | 208.67 | 601.92 | [Record](../../results/early_top/cell-32.json) · [Logits](../../results/early_top/cell-32.npz) |
<!-- END matrix -->

## Paired effects

C averages the loss change from enabling coupling over the two states of pair bias. P does the converse. Negative changes favor the enabled component. CP in the effects table is the full difference of differences, C1 minus C0, twice the conventional factorial interaction. For example, a negative interaction means coupling helps more or hurts less when pair bias is enabled. C0 and C1 give the simple effects with bias absent and present, respectively. P0 and P1 do the same for pair bias at the two coupling settings. Joint compares both enabled with both disabled. See the [equations and sign conventions](early-factorial-plan.md#estimands-and-decision) and [numerical code](../../src/collider_ml/evaluation/factorial_estimates.py).

Report each seed separately. SD measures between-seed dispersion conditional on this dataset and procedure. Seeds vary initialization, dropout streams and training order together. For the [sign test](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/signtest.htm) exclude exact zero ties. All ties means no evidence. Use [exact binomial bounds](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html) for the fraction negative among non-ties. Correct the three two-sided tests with [Holm's procedure](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html). A directional conclusion requires an adjusted p below the planned threshold and agreement of the majority direction and mean. This procedure tests the signs, with limited power for modest effects. A positive or zero mean contradicts the prediction of a negative mean in these runs even if the sign test is inconclusive.

For separate pointwise intervals over jets, average the contrast at each jet over the complete seed set before applying a [paired, class-stratified standard error](ablation-plan.md). The jet intervals condition on the trained networks and assume independent jets within each class. They omit seed uncertainty. We never treat all jet and seed combinations as independent. There is no simultaneous coverage claim for the intervals.

<!-- BEGIN effects -->
| Seed | C | P | CP | C0 | C1 | P0 | P1 | joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1491883002 | −0.000578 | +0.000665 | −0.004183 | +0.001513 | −0.002669 | +0.002756 | −0.001426 | +0.000087 |
| 1592698377 | −0.003997 | −0.004410 | −0.003512 | −0.002241 | −0.005753 | −0.002654 | −0.006166 | −0.008407 |
| 15324323 | +0.000332 | +0.002628 | −0.006811 | +0.003737 | −0.003074 | +0.006033 | −0.000777 | +0.002960 |
| 2147167773 | −0.001892 | +0.003425 | −0.001285 | −0.001250 | −0.002535 | +0.004067 | +0.002783 | +0.001533 |
| 1403467358 | −0.002233 | +0.000198 | −0.000178 | −0.002144 | −0.002322 | +0.000287 | +0.000109 | −0.002035 |
| 1785332468 | −0.001303 | +0.001699 | −0.004066 | +0.000730 | −0.003336 | +0.003732 | −0.000334 | +0.000396 |
| 1121982622 | −0.006874 | +0.005978 | −0.006693 | −0.003528 | −0.010221 | +0.009325 | +0.002632 | −0.000896 |
| 1285844343 | −0.006874 | +0.003144 | −0.007870 | −0.002939 | −0.010809 | +0.007079 | −0.000791 | −0.003730 |

| Contrast | Mean | Median | SD | Jet SE | Conditional 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coupling | −0.002928 | −0.002063 | 0.002742 | 0.000229 | −0.003376 to −0.002479 |
| Pair bias | +0.001666 | +0.002163 | 0.003044 | 0.000190 | +0.001294 to +0.002038 |
| Interaction | −0.004325 | −0.004124 | 0.002714 | 0.000405 | −0.005119 to −0.003530 |
| Coupling, no pair bias | −0.000765 | −0.001697 | 0.002518 | — | — |
| Coupling with pair bias | −0.005090 | −0.003205 | 0.003519 | — | — |
| Pair bias, no coupling | +0.003828 | +0.003900 | 0.003806 | — | — |
| Pair bias with coupling | −0.000496 | −0.000556 | 0.002780 | — | — |
| Both minus neither | −0.001262 | −0.000404 | 0.003547 | — | — |

The confidence limits in the next table concern the probability of a negative difference over non-tied seeds. The null assigns equal probability to either sign.

| Primary | Negative | Positive | Zero | Exact 95% interval | Two-sided p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coupling | 7 | 1 | 0 | 0.4735 to 0.9968 | 0.0703125 | 0.140625 |
| Pair bias | 1 | 7 | 0 | 0.0032 to 0.5265 | 0.0703125 | 0.140625 |
| Interaction | 8 | 0 | 0 | 0.6306 to 1.0000 | 0.0078125 | 0.0234375 |

[Full-precision cell means](../../results/early_top/losses.tsv) · [Independent calculation in R](../../scripts/verify_factorial_sign.R)
<!-- END effects -->

## Repeated signal momenta

The [source comparison](top-source-overlap.md) found equal generator-level signal four-vectors among otherwise distinct jets. We [fixed a common subset before training](early-truth-plan.md) and [verified the exclusions](../../results/early_top/truth.json) from training and validation alone. We re-score the same predictions. No fit or model selection uses these identifiers. Equality at source precision cannot establish that two records come from the same simulated event. The original measurements and tests remain primary. We make no additional significance tests here.

<!-- BEGIN truth -->
Original panel 32,000 jets (15,650 QCD, 16,350 top). Stricter panel 31,675 jets (15,650 QCD, 16,025 top). We drop 299 signal jets matching a stored top four-momentum in training and 26 first seen in earlier validation rows. Only signal has this key. Difficulty and class balance can change.

The first count below is the number of extra copies within that seed's training order. The second counts original validation jets with a truth match among those sampled rows. The common exclusion also covers earlier source rows outside the samples. It leaves the training orders unchanged.

| Training seed | Extra signal copies within order | Validation jets matching order |
| --- | ---: | ---: |
| 1491883002 | 375 | 89 |
| 1592698377 | 455 | 69 |
| 15324323 | 421 | 84 |
| 2147167773 | 426 | 74 |
| 1403467358 | 364 | 65 |
| 1785332468 | 425 | 68 |
| 1121982622 | 367 | 78 |
| 1285844343 | 421 | 78 |

Raw loss in nats per jet. Parentheses are within-row differences from our control. Bold marks a lowest loss in a complete row with unequal results.

| Loss ↓ | 11 both (ours) | 00 neither (our control) | 10 coupling (ours) | 01 pair bias (ours) |
| --- | ---: | ---: | ---: | ---: |
| 1491883002 · Original | 0.175161<br>(+0.000087) | **0.175074** | 0.176587<br>(+0.001513) | 0.177830<br>(+0.002756) |
| 1491883002 · Stricter | 0.175262<br>(+0.000113) | **0.175149** | 0.176812<br>(+0.001663) | 0.177907<br>(+0.002757) |
| 1592698377 · Original | **0.173259**<br>(−0.008407) | 0.181666 | 0.179425<br>(−0.002241) | 0.179012<br>(−0.002654) |
| 1592698377 · Stricter | **0.173944**<br>(−0.008718) | 0.182662 | 0.180313<br>(−0.002349) | 0.179870<br>(−0.002793) |
| 15324323 · Original | 0.185734<br>(+0.002960) | **0.182774** | 0.186511<br>(+0.003737) | 0.188807<br>(+0.006033) |
| 15324323 · Stricter | 0.186542<br>(+0.002833) | **0.183709** | 0.187314<br>(+0.003605) | 0.189176<br>(+0.005467) |
| 2147167773 · Original | 0.175214<br>(+0.001533) | 0.173682 | **0.172432**<br>(−0.001250) | 0.177749<br>(+0.004067) |
| 2147167773 · Stricter | 0.175459<br>(+0.001342) | 0.174117 | **0.172831**<br>(−0.001286) | 0.178048<br>(+0.003931) |
| 1403467358 · Original | 0.176364<br>(−0.002035) | 0.178399 | **0.176254**<br>(−0.002144) | 0.178686<br>(+0.000287) |
| 1403467358 · Stricter | 0.176127<br>(−0.002323) | 0.178450 | **0.176096**<br>(−0.002354) | 0.178525<br>(+0.000075) |
| 1785332468 · Original | 0.175290<br>(+0.000396) | **0.174894** | 0.175624<br>(+0.000730) | 0.178626<br>(+0.003732) |
| 1785332468 · Stricter | 0.175815<br>(+0.000426) | **0.175389** | 0.176177<br>(+0.000788) | 0.179456<br>(+0.004067) |
| 1121982622 · Original | 0.174464<br>(−0.000896) | 0.175360 | **0.171832**<br>(−0.003528) | 0.184685<br>(+0.009325) |
| 1121982622 · Stricter | 0.174726<br>(−0.000770) | 0.175496 | **0.172114**<br>(−0.003382) | 0.185363<br>(+0.009867) |
| 1285844343 · Original | **0.171490**<br>(−0.003730) | 0.175220 | 0.172281<br>(−0.002939) | 0.182299<br>(+0.007079) |
| 1285844343 · Stricter | **0.171817**<br>(−0.003569) | 0.175386 | 0.172609<br>(−0.002777) | 0.182422<br>(+0.007037) |

Paired effects in nats per jet over complete seed blocks. Each entry gives the original effect followed by the effect on the stricter subset.

| Seed | Coupling | Pair bias | Interaction | Both minus neither |
| --- | ---: | ---: | ---: | ---: |
| 1491883002 | −0.000578 / −0.000491 | +0.000665 / +0.000603 | −0.004183 / −0.004308 | +0.000087 / +0.000113 |
| 1592698377 | −0.003997 / −0.004137 | −0.004410 / −0.004581 | −0.003512 / −0.003577 | −0.008407 / −0.008718 |
| 15324323 | +0.000332 / +0.000485 | +0.002628 / +0.002347 | −0.006811 / −0.006239 | +0.002960 / +0.002833 |
| 2147167773 | −0.001892 / −0.001938 | +0.003425 / +0.003280 | −0.001285 / −0.001302 | +0.001533 / +0.001342 |
| 1403467358 | −0.002233 / −0.002376 | +0.000198 / +0.000053 | −0.000178 / −0.000044 | −0.002035 / −0.002323 |
| 1785332468 | −0.001303 / −0.001427 | +0.001699 / +0.001852 | −0.004066 / −0.004429 | +0.000396 / +0.000426 |
| 1121982622 | −0.006874 / −0.007009 | +0.005978 / +0.006239 | −0.006693 / −0.007255 | −0.000896 / −0.000770 |
| 1285844343 | −0.006874 / −0.006691 | +0.003144 / +0.003122 | −0.007870 / −0.007829 | −0.003730 / −0.003569 |

| Contrast | Original mean | Stricter mean | Seed signs changed | Mean sign changed |
| --- | ---: | ---: | ---: | ---: |
| Coupling | −0.002928 | −0.002948 | 0/8 | No |
| Pair bias | +0.001666 | +0.001615 | 0/8 | No |
| Interaction | −0.004325 | −0.004373 | 0/8 | No |
| Both minus neither | −0.001262 | −0.001333 | 0/8 | No |

No mean changes sign on the stricter panel. This does not establish equivalence.
<!-- END truth -->

## Release verification

<!-- BEGIN replay -->
Replaying 32 released Top fits reproduced both logits exactly for 1,024,000 of 1,024,000 predictions on the same 32,000 validation jets. 0 decisions changed.

[Pinned weights](https://huggingface.co/BurnyCoder/collider-ml-top-early-factorial/tree/93e3ed2d003ca22663f51c53bbda84fbd27ea893) on NVIDIA GeForce RTX 5070 Laptop GPU with PyTorch 2.11.0+cu128. The last column counts changed decisions or absolute probability differences above 0.0001. The exact column requires both logits to match. The [procedure](early-replay-plan.md) checks stored outputs on the same inputs. It cannot establish training reproducibility across platforms. [All changes](../../results/early_top/replay.npz) · [Per-run diagnostics](../../results/early_top/replay.json)

| Cell | Seed | CP | Saved AUC | Restored AUC | Exact | Max abs. Δp | Flips | Flagged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1491883002 | 11 | 0.980491 | 0.980491 | 32,000/32,000 | 0 | 0 | 0 |
| 2 | 1491883002 | 00 | 0.980504 | 0.980504 | 32,000/32,000 | 0 | 0 | 0 |
| 3 | 1491883002 | 10 | 0.979933 | 0.979933 | 32,000/32,000 | 0 | 0 | 0 |
| 4 | 1491883002 | 01 | 0.979657 | 0.979657 | 32,000/32,000 | 0 | 0 | 0 |
| 5 | 1592698377 | 00 | 0.980846 | 0.980846 | 32,000/32,000 | 0 | 0 | 0 |
| 6 | 1592698377 | 10 | 0.980689 | 0.980689 | 32,000/32,000 | 0 | 0 | 0 |
| 7 | 1592698377 | 01 | 0.980586 | 0.980586 | 32,000/32,000 | 0 | 0 | 0 |
| 8 | 1592698377 | 11 | 0.981270 | 0.981270 | 32,000/32,000 | 0 | 0 | 0 |
| 9 | 15324323 | 10 | 0.979151 | 0.979151 | 32,000/32,000 | 0 | 0 | 0 |
| 10 | 15324323 | 01 | 0.977225 | 0.977225 | 32,000/32,000 | 0 | 0 | 0 |
| 11 | 15324323 | 11 | 0.979075 | 0.979075 | 32,000/32,000 | 0 | 0 | 0 |
| 12 | 15324323 | 00 | 0.980651 | 0.980651 | 32,000/32,000 | 0 | 0 | 0 |
| 13 | 2147167773 | 01 | 0.979746 | 0.979746 | 32,000/32,000 | 0 | 0 | 0 |
| 14 | 2147167773 | 11 | 0.980529 | 0.980529 | 32,000/32,000 | 0 | 0 | 0 |
| 15 | 2147167773 | 00 | 0.980242 | 0.980242 | 32,000/32,000 | 0 | 0 | 0 |
| 16 | 2147167773 | 10 | 0.981369 | 0.981369 | 32,000/32,000 | 0 | 0 | 0 |
| 17 | 1403467358 | 11 | 0.981299 | 0.981299 | 32,000/32,000 | 0 | 0 | 0 |
| 18 | 1403467358 | 00 | 0.979634 | 0.979634 | 32,000/32,000 | 0 | 0 | 0 |
| 19 | 1403467358 | 10 | 0.981185 | 0.981185 | 32,000/32,000 | 0 | 0 | 0 |
| 20 | 1403467358 | 01 | 0.979990 | 0.979990 | 32,000/32,000 | 0 | 0 | 0 |
| 21 | 1785332468 | 00 | 0.980157 | 0.980157 | 32,000/32,000 | 0 | 0 | 0 |
| 22 | 1785332468 | 10 | 0.980147 | 0.980147 | 32,000/32,000 | 0 | 0 | 0 |
| 23 | 1785332468 | 01 | 0.980929 | 0.980929 | 32,000/32,000 | 0 | 0 | 0 |
| 24 | 1785332468 | 11 | 0.980239 | 0.980239 | 32,000/32,000 | 0 | 0 | 0 |
| 25 | 1121982622 | 10 | 0.980774 | 0.980774 | 32,000/32,000 | 0 | 0 | 0 |
| 26 | 1121982622 | 01 | 0.978212 | 0.978212 | 32,000/32,000 | 0 | 0 | 0 |
| 27 | 1121982622 | 11 | 0.980220 | 0.980220 | 32,000/32,000 | 0 | 0 | 0 |
| 28 | 1121982622 | 00 | 0.980041 | 0.980041 | 32,000/32,000 | 0 | 0 | 0 |
| 29 | 1285844343 | 01 | 0.979294 | 0.979294 | 32,000/32,000 | 0 | 0 | 0 |
| 30 | 1285844343 | 11 | 0.980940 | 0.980940 | 32,000/32,000 | 0 | 0 | 0 |
| 31 | 1285844343 | 00 | 0.980706 | 0.980706 | 32,000/32,000 | 0 | 0 | 0 |
| 32 | 1285844343 | 10 | 0.980817 | 0.980817 | 32,000/32,000 | 0 | 0 | 0 |
<!-- END replay -->

## Resources

Times include loading, initialization, training and the single validation measurement up to capture, excluding subsequent publication. Device peak is the maximum live allocation reported by [PyTorch](https://docs.pytorch.org/docs/2.11/notes/cuda.html#memory-management). Reserved device memory, CPU and host RAM are sampled maxima. Host figures include unrelated programs. The release preserves the training trajectories, hardware snapshots, probabilities and true classes for the same examples in every cell.

<!-- BEGIN costs -->
32/32 validation endpoints retained. 0 remaining. This status changes after verification. It cannot show whether a training process is active. The original queue stays paused. Completed cells took 470.4 minutes through endpoint capture. The highest recorded GPU allocation was 2.31 GiB and sampled host usage reached 18.22 GiB. Local hardware, no cloud charges. Energy was not metered. Latest cell 32. Whole GPU at 14/14 training logs had median activity 34% and maximum sampled memory use 4.47 GiB.

| Cell | Time (s) | Peak allocated (GiB) | Reserved (GiB) | CPU (%) | RAM (GiB) | Restarts | Device-wide samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 906.7 | 2.315 | 4.588 | 18.0 | 17.79 | 0 | Whole GPU at 14/14 training logs had median activity 34.5% and maximum sampled memory use 4.55 GiB. |
| 2 | 878.4 | 2.315 | 4.588 | 19.0 | 17.86 | 0 | Whole GPU at 14/14 training logs had median activity 32.5% and maximum sampled memory use 4.55 GiB. |
| 3 | 881.7 | 2.315 | 4.588 | 16.0 | 17.78 | 0 | Whole GPU at 14/14 training logs had median activity 35.5% and maximum sampled memory use 4.56 GiB. |
| 4 | 881.7 | 2.315 | 4.588 | 15.7 | 17.67 | 0 | Whole GPU at 14/14 training logs had median activity 31.5% and maximum sampled memory use 4.55 GiB. |
| 5 | 878.6 | 2.315 | 4.588 | 21.5 | 17.71 | 0 | Whole GPU at 14/14 training logs had median activity 32.5% and maximum sampled memory use 4.47 GiB. |
| 6 | 883.9 | 2.315 | 4.588 | 18.0 | 17.78 | 0 | Whole GPU at 14/14 training logs had median activity 33% and maximum sampled memory use 4.47 GiB. |
| 7 | 882.6 | 2.315 | 4.588 | 22.3 | 17.78 | 0 | Whole GPU at 14/14 training logs had median activity 33% and maximum sampled memory use 4.48 GiB. |
| 8 | 885.4 | 2.315 | 4.588 | 28.8 | 17.80 | 0 | Whole GPU at 14/14 training logs had median activity 35.5% and maximum sampled memory use 4.47 GiB. |
| 9 | 880.1 | 2.315 | 4.588 | 22.3 | 17.77 | 0 | Whole GPU at 14/14 training logs had median activity 34.5% and maximum sampled memory use 4.47 GiB. |
| 10 | 878.9 | 2.315 | 4.588 | 25.1 | 18.17 | 0 | Whole GPU at 14/14 training logs had median activity 33% and maximum sampled memory use 4.47 GiB. |
| 11 | 885.1 | 2.315 | 4.588 | 21.3 | 17.69 | 0 | Whole GPU at 14/14 training logs had median activity 33.5% and maximum sampled memory use 4.47 GiB. |
| 12 | 879.9 | 2.315 | 4.588 | 23.7 | 17.73 | 0 | Whole GPU at 14/14 training logs had median activity 32% and maximum sampled memory use 4.47 GiB. |
| 13 | 878.5 | 2.315 | 4.588 | 20.9 | 17.73 | 0 | Whole GPU at 14/14 training logs had median activity 33% and maximum sampled memory use 4.47 GiB. |
| 14 | 882.7 | 2.315 | 4.588 | 20.4 | 17.67 | 0 | Whole GPU at 14/14 training logs had median activity 35% and maximum sampled memory use 4.47 GiB. |
| 15 | 880.1 | 2.315 | 4.588 | 20.3 | 17.71 | 0 | Whole GPU at 14/14 training logs had median activity 33% and maximum sampled memory use 4.47 GiB. |
| 16 | 880.5 | 2.315 | 4.588 | 19.4 | 17.74 | 0 | Whole GPU at 14/14 training logs had median activity 33.5% and maximum sampled memory use 4.48 GiB. |
| 17 | 880.6 | 2.315 | 4.588 | 21.5 | 17.74 | 0 | Whole GPU at 14/14 training logs had median activity 33.5% and maximum sampled memory use 4.47 GiB. |
| 18 | 881.2 | 2.315 | 4.588 | 18.0 | 17.70 | 0 | Whole GPU at 14/14 training logs had median activity 33% and maximum sampled memory use 4.47 GiB. |
| 19 | 883.5 | 2.315 | 4.588 | 21.6 | 18.09 | 0 | Whole GPU at 14/14 training logs had median activity 34% and maximum sampled memory use 4.48 GiB. |
| 20 | 882.5 | 2.315 | 4.588 | 18.2 | 17.84 | 0 | Whole GPU at 14/14 training logs had median activity 31.5% and maximum sampled memory use 4.47 GiB. |
| 21 | 873.3 | 2.315 | 4.588 | 22.0 | 18.03 | 0 | Whole GPU at 14/14 training logs had median activity 31% and maximum sampled memory use 4.46 GiB. |
| 22 | 882.6 | 2.315 | 4.588 | 18.0 | 17.93 | 0 | Whole GPU at 14/14 training logs had median activity 35% and maximum sampled memory use 4.46 GiB. |
| 23 | 881.1 | 2.315 | 4.588 | 18.1 | 17.97 | 0 | Whole GPU at 14/14 training logs had median activity 34% and maximum sampled memory use 4.46 GiB. |
| 24 | 883.8 | 2.315 | 4.588 | 19.1 | 17.98 | 0 | Whole GPU at 14/14 training logs had median activity 36% and maximum sampled memory use 4.47 GiB. |
| 25 | 881.4 | 2.315 | 4.588 | 22.0 | 18.06 | 0 | Whole GPU at 14/14 training logs had median activity 36% and maximum sampled memory use 4.46 GiB. |
| 26 | 882.7 | 2.315 | 4.588 | 17.3 | 18.07 | 0 | Whole GPU at 14/14 training logs had median activity 33.5% and maximum sampled memory use 4.46 GiB. |
| 27 | 883.6 | 2.315 | 4.588 | 17.2 | 18.09 | 0 | Whole GPU at 14/14 training logs had median activity 35% and maximum sampled memory use 4.48 GiB. |
| 28 | 881.9 | 2.315 | 4.588 | 17.7 | 18.13 | 0 | Whole GPU at 14/14 training logs had median activity 33.5% and maximum sampled memory use 4.47 GiB. |
| 29 | 878.4 | 2.315 | 4.588 | 21.2 | 18.12 | 0 | Whole GPU at 14/14 training logs had median activity 33% and maximum sampled memory use 4.46 GiB. |
| 30 | 881.0 | 2.315 | 4.588 | 17.6 | 18.15 | 0 | Whole GPU at 14/14 training logs had median activity 35% and maximum sampled memory use 4.46 GiB. |
| 31 | 878.4 | 2.315 | 4.588 | 17.0 | 18.22 | 0 | Whole GPU at 14/14 training logs had median activity 34% and maximum sampled memory use 4.47 GiB. |
| 32 | 881.1 | 2.315 | 4.588 | 18.4 | 18.19 | 0 | Whole GPU at 14/14 training logs had median activity 34% and maximum sampled memory use 4.47 GiB. |
<!-- END costs -->

## What could still change the conclusion?

A different training horizon, learning rate, width, regularization, optimizer or data source may change the result. The seed draw cannot stand in for all of these. Using the same order within each seed reduces one source of noise but cannot guarantee identical device arithmetic. The same jets inform all four models and all blocks. The development panel may contain related events. The [failed shuffled-label check](validation-controls.md) still limits claims of a fully controlled benchmark. A change to these two paths together does not isolate a particular physical mechanism or amount to a test of Lorentz symmetry.

[Reproduction guide](../../docs/reproducibility.md) · [Input evidence](../../results/early_top/inputs.json) · [Verifier](../../scripts/audit_factorial.py) · [Exact test fixtures](../../tests/fixtures/factorial_sign.tsv) · [Broader review](independent-review.md)
