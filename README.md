# Can particle pairs improve jet tagging?

A jet is a spray of particles. A fast top quark can decay into several smaller sprays that a detector reconstructs as one jet. Other processes in quantum chromodynamics (QCD) can look similar. On [simulated Top jets](https://zenodo.org/records/2603256), we asked whether a network could tell them apart more reliably by comparing particle pairs in the jet’s own rest frame and letting two kinds of internal features interact.

**What we added.** [Petitjean et al. developed L-GATr-slim](https://arxiv.org/abs/2512.17011), the neural network we started from. Our contribution is [a specific combination of two changes](docs/architecture.md). Each particle pair can change how much attention the particles pay to one another, using measurements in the jet’s rest frame. The network can also pass information both ways between features with a direction and features without one. Our main Top model is **M2v3 (ours)**. We implemented and trained it in PyTorch.

**Where ours did better.** M2v3 (ours) made more correct decisions, ranked signal jets higher relative to background, and gave lower log loss than both of our local fits of [Petitjean et al.’s L-GATr-slim](https://arxiv.org/abs/2512.17011). The larger [resampling check](reports/reviews/precision.md) favors our extension over the widened baseline when keeping half the signal jets (R50). The stricter cut (R30) and both rejection comparisons with the original-width baseline remain uncertain.

**Where ours did worse.** Both local fits of the prior Top transformer took less [recorded training time](results/_provenance.json) and had slightly lower [binned calibration error](#curves-uncertainty-and-physical-diagnostics) on the full test set, before and after adjusting confidence. The [paired ranges](reports/reviews/direct-comparisons.md) for both calibration differences against the wider baseline include zero. M2v2 (ours, earlier) also lost to both on log loss and background rejection. These are [measured tradeoffs](results/_score_audit.json) for one benchmark training seed. Repeated inputs across splits, [shared simulated top momenta](reports/reviews/top-source-overlap.md), a failed shuffled-label control and use of earlier test results during development limit generalization. The full-length comparison cannot isolate which change helped learning.

**A different task.** We trained M4a (ours) from scratch to separate [quark and gluon jets](https://zenodo.org/records/3164691) using particle identities. Our proposed second track would adapt [Bhimji et al.’s OmniLearned](https://arxiv.org/abs/2510.24066). That proposal has no measured outcome here.

<!-- BEGIN qg -->
**Which model made smaller probability errors?** Lower raw log loss is better. We compared the same two fitted models on 200,000 Pythia jets and 200,000 Herwig jets. Bold marks the lower observed loss in nats per jet.

| Test jets | M4a (ours) | L-GATr-slim (prior) | Left − right [95% interval] | Lower loss |
| --- | ---: | ---: | ---: | ---: |
| Pythia | 0.370976 | **0.370019** | +0.000957 [+0.000538, +0.001411] | L-GATr-slim (prior) |
| Herwig | 0.610429 | **0.603566** | +0.006863 [+0.006260, +0.007466] | L-GATr-slim (prior) |

The Pythia result contradicts our prediction that M4a (ours) would beat the same-width baseline. Moving from Pythia to Herwig changed loss by **+0.239453 [+0.234955, +0.243910]** for M4a (ours) versus **+0.233547 [+0.229268, +0.237904]** for L-GATr-slim (prior). The change for M4a (ours) agrees with our prediction of higher loss. The gap between models changed by +0.005906 [+0.005161, +0.006631] nats per jet.

The pointwise 95% intervals hold both fits fixed and assume independent samples across simulations. They exclude training variation and uncertainty about how well either simulation describes real jets. [QG predictions and results](reports/reviews/qg-comparison.md) · [Paired estimates](results/qg_followup/generator_slim.json)

**Early Top training.** 32/32 fits at 2,500 updates. Over 8 complete seed blocks, enabling both additions (ours) gave lower mean validation loss than our same-width control with both off (0.175872 vs 0.177133 nats per jet). Both together beat neither in 4/8 blocks. This comparison differs from the interaction, which measures how the effect of one addition depends on the other. No mean changes sign on the stricter panel. This does not establish equivalence. [Matched validation scores and tests](#early-top-training-in-matched-seed-blocks)
<!-- END qg -->

[Interactive explorer](https://burnycoder.github.io/collider-physics-machine-learning/) · [Paper](reports/paper.pdf) · [Independent CPU checks](reports/reviews/cpu-audit.md) · [Earlier review](reports/reviews/independent-review.md) · [Evidence and corrections](results/README.md) · [Model collection](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb)

<!-- BEGIN main-comparison -->
## Main Top result against the widened prior baseline

Both models saw the same 404,000 test jets. Accuracy measures correct decisions and AUC measures ranking. R50 and R30 measure background rejection at two signal efficiencies. NLL and Brier measure probability errors. ECE measures binned calibration error. (T) uses validation temperature scaling.

**Bold means the better observed value.** The arrows tell you which way is better. Differences always subtract the right model from the left. Accuracy differences use percentage points (pp). The final column asks whether a pointwise interval excludes zero. The first range uses 2,000 paired bootstrap resamples within each class. For rejection the second line, where available, uses 100,000 draws on the same panel. Both condition on fixed weights and temperatures. An unresolved comparison can still have a better point estimate. The ECE ranges show resampling spread only. Time is elapsed training time.

| Metric | M2v3 (ours) | B2 (prior, widened here) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.295%** | 94.168% | +0.127 pp | [+0.087 pp, +0.166 pp] | M2v3 (ours) |
| AUC ↑ | **0.987298** | 0.986720 | +0.000578 | [+0.000506, +0.000648] | M2v3 (ours) |
| NLL ↓ | **0.142859** | 0.145948 | -0.003089 | [-0.003481, -0.002686] | M2v3 (ours) |
| NLL(T) ↓ | **0.141886** | 0.144969 | -0.003083 | [-0.003430, -0.002721] | M2v3 (ours) |
| R50 ↑ | **573.62** | 531.35 | +42.27 | [+0.00, +84.35]<br>100,000 draws [+3.01, +84.67] | Unresolved<br>M2v3 (ours) |
| R30 ↑ | **2347.84** | 2294.48 | +53.36 | [-335.91, +506.96]<br>100,000 draws [-336.96, +496.02] | Unresolved<br>Unresolved |
| Brier ↓ | **0.042175** | 0.043110 | -0.000934 | [-0.001071, -0.000803] | M2v3 (ours) |
| ECE ↓ | 0.007588 | **0.007426** | +0.000162 | [-0.000229, +0.000551] | Descriptive |
| ECE(T) ↓ | 0.001435 | **0.001386** | +0.000049 | [-0.000522, +0.000719] | Descriptive |
| Time ↓ | 6.573 h | **4.589 h** | +1.984 h | — | Descriptive |

[Raw scores and paired differences](results/_direct.json) · [Other baselines and both exclusion policies](reports/reviews/direct-comparisons.md) · [Rejection precision](reports/reviews/precision.md) · [Time](results/_provenance.json)

**Training differed.** Both selected models reached 100,000 updates. M2v3 (ours) restarted after update 80,000 and reshuffled midway through a pass. Our [reconstruction](reports/reviews/training-records.md) implies 63,090 training rows seen 12 times by M2v3 (ours) versus 0 by B2 (prior, widened here). Exact row histories were never logged. Just before the restart, validation log loss was already lower for M2v3 (ours) (0.15088) than for B2 (prior, widened here) (0.15367) or B1 (prior) (0.15124). The restart’s effect on the final gap is unknown.

**CPU reproducibility.** On fixed validation examples, 41 of 64 model–jet pairs exceeded the raw score tolerance on CPU. Predicted classes changed in 0 pairs. The same jets recur across models. This small check cannot estimate the mismatch rate. [Independent review and sample](reports/reviews/independent-2026-12-29.md)
<!-- END main-comparison -->

![Our extension and the widened prior baseline on simulated Top jets. A real example from the simulation, paired differences and study limitations.](assets/figures/x_twitter_summary.png)

## What changed on the same jets?

**Who did what.** “Ours” identifies our proposed extensions. “Prior” identifies an architecture developed by other researchers. We trained the local baselines here, so their weights and training settings differ from those in the [published comparisons](#published-baseline-landscape). Our controls deliberately disturb the data. They test the evaluation procedure.

* **M2v3 (ours)** combines the [new gates](src/collider_ml/models/coupled_slim.py) and [smooth pair bias](src/collider_ml/models/lund_bias.py). **M2v2 (ours, earlier)** used a hard floor for pair quantities, a different schedule and different regularization. **M4a (ours)** adapts the later design to the quark–gluon task (QG).
* **B1 (prior)** uses [Petitjean et al.’s L-GATr-slim](https://github.com/heidelberg-hepml/lgatr) at its original width. **B2 (prior, widened here)** changes the [scalar width](configs/t1_b2_c2_matched_muon_reg.yaml) to come close to our parameter count. Both share the Top inputs, optimizer recipe, regularization settings, update budget and checkpoint criterion with M2v3 (ours). Model size, [training exposure](reports/reviews/training-records.md), random number consumption, wall time and development effort differ.
* **C2 (prior, adapted here)** uses [Komiske et al.’s Particle Flow Network (PFN)](https://arxiv.org/abs/1810.05165) with [our detector features and smaller training budget](configs/t1_c2_top.yaml). In historical transformer filenames, the nickname `C2` refers to our combination in M2v2 (ours, earlier).

### Better and worse by metric

Each row compares the left model with the next column on the **same test jets**. Better means higher accuracy, ranking (AUC) or rejection (R50, R30), or lower log loss (NLL), squared probability error (Brier), binned calibration error (ECE) or recorded training time. **(T)** uses a temperature fitted on validation data. **Time** compares recorded elapsed hours for the training recipes, including their different budgets and restarts. Transferring fixed weights to a different simulation takes no additional training.

<!-- BEGIN verdict -->
| Our model | Compared with | Better for ours | Worse for ours | Equal |
| --- | ---: | ---: | ---: | ---: |
| M2v3 (ours) | B2 (prior, widened here) | Accuracy, AUC, NLL, NLL(T), R50, R30, Brier | ECE, ECE(T), Time | — |
| M2v3 (ours) | B1 (prior) | Accuracy, AUC, NLL, NLL(T), R50, R30, Brier | ECE, ECE(T), Time | — |
| M2v3 (ours) | C2 (prior, adapted here) | Accuracy, AUC, NLL, NLL(T), R50, R30, Brier | ECE, ECE(T), Time | — |
| M2v3 (ours) | M2v2 (ours, earlier) | Accuracy, AUC, NLL, NLL(T), R50, R30, Brier, ECE, ECE(T) | Time | — |
| M2v2 (ours, earlier) | B2 (prior, widened here) | Accuracy, AUC, Brier | NLL, NLL(T), R50, R30, ECE, ECE(T), Time | — |
| M2v2 (ours, earlier) | B1 (prior) | Accuracy | AUC, NLL, NLL(T), R50, R30, Brier, ECE, ECE(T), Time | — |
| M2v2 (ours, earlier) | C2 (prior, adapted here) | Accuracy, AUC, NLL, NLL(T), R50, R30, Brier | ECE, ECE(T), Time | — |
| M4a (ours) · Pythia | L-GATr-slim (prior) | — | Accuracy, AUC, NLL, NLL(T), R50, R30, Brier, ECE, ECE(T), Time | — |
| M4a (ours) · Herwig | L-GATr-slim (prior) | Accuracy, NLL(T), ECE(T) | AUC, NLL, R50, R30, Brier, ECE | — |
<!-- END verdict -->

These are observed directions at full precision. A small difference may be indistinguishable from sampling variation. See the [scores next to each other](#other-top-comparisons-on-the-full-test-set) and [paired intervals for both samples](reports/reviews/direct-comparisons.md). Timing and binned calibration comparisons are descriptive. [Definitions](reports/standardized-methods-review.md) · [Test scores](results/_score_audit.json) · [Training time](results/_provenance.json)

### Does the Top comparison survive excluding repeated inputs?

<!-- BEGIN headline -->
From 404,000 to 396,909 Top test jets after excluding matches to training or validation and keeping one copy of each remaining input. M2v3 (ours) and B2 (prior, widened here) keep the same fitted weights. The paired ranges use the same procedure as the full sample.

| Metric | M2v3 (ours) | B2 (prior, widened here) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.290%** | 94.166% | +0.124 pp | [+0.085 pp, +0.161 pp] | M2v3 (ours) |
| AUC ↑ | **0.987294** | 0.986724 | +0.000569 | [+0.000495, +0.000640] | M2v3 (ours) |
| NLL ↓ | **0.142878** | 0.145928 | -0.003050 | [-0.003439, -0.002643] | M2v3 (ours) |
| NLL(T) ↓ | **0.141903** | 0.144951 | -0.003048 | [-0.003388, -0.002686] | M2v3 (ours) |
| R50 ↑ | **573.36** | 531.86 | +41.50 | [+2.62, +83.75]<br>100,000 draws [+1.47, +84.06] | M2v3 (ours)<br>M2v3 (ours) |
| R30 ↑ | **2390.17** | 2306.79 | +83.38 | [-315.84, +556.64]<br>100,000 draws [-314.34, +546.99] | Unresolved<br>Unresolved |
| Brier ↓ | **0.042188** | 0.043116 | -0.000928 | [-0.001057, -0.000793] | M2v3 (ours) |
| ECE ↓ | 0.007653 | **0.007451** | +0.000202 | [-0.000175, +0.000570] | Descriptive |
| ECE(T) ↓ | 0.001487 | **0.001454** | +0.000033 | [-0.000594, +0.000731] | Descriptive |

**How much does the number of resamples matter?** With 100,000 paired draws per panel, the M2v3 (ours) minus B2 (prior, widened here) R50 interval is [+3.01, +84.67] on the full sample and [+1.47, +84.06] after filtering. In independent batches of 2,000 draws, the respective lower bounds were positive in 47/50 and 39/50 batches. This measures simulation variability on fixed scores. It cannot resolve uncertainty from the original split, training or adaptive selection. R30 against B2 (prior, widened here) and both rejection intervals against B1 (prior) still span zero. [Endpoint precision](reports/reviews/precision.md) · [Exclusion rules](docs/datasets.md)

**Shared generator-level momentum.** Among the 396,909 remaining Top test jets, 5,597 more signal jets share their exact stored generator-level top four-momentum with an earlier row. The first occurrence was in training for 3,721, validation for 1,277 and test for 599. There are also 4,420 additional validation matches. The stricter filter leaves 391,312 test jets. The leading one and three particles gave the same groups as complete inputs. Shared truth momentum suggests possible dependence. It cannot identify an event with certainty. The networks never received these truth fields. Removing only signal jets also changes class balance.

M2v3 (ours) keeps lower raw loss and higher AUC than B1 (prior) and B2 (prior, widened here) under every policy. Here are the strictest results on identical rows. Only the raw loss has a paired 95% range here, using a class-stratified normal approximation for fixed fits. The other changes are descriptive. [All masks and baselines](reports/reviews/top-source-overlap.md)

| Metric | M2v3 (ours) | B2 (prior, widened here) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.269%** | 94.145% | +0.124 pp | — | Descriptive |
| AUC ↑ | **0.987279** | 0.986712 | +0.000567 | — | Descriptive |
| NLL ↓ | **0.143280** | 0.146301 | -0.003021 | [-0.003428, -0.002614] | M2v3 (ours) |
| R50 ↑ | **571.71** | 530.44 | +41.27 | — | Descriptive |
| R30 ↑ | **2390.17** | 2306.79 | +83.38 | — | Descriptive |

#### How much of the loss gap comes from repeated training inputs?

Exactly 4,727 Top test jets match a complete training input. Lower raw log loss is better. Each difference subtracts the indicated prior baseline from M2v3 (ours). Negative values favor our model. To restore the original class mix, weight each unmatched class by its share of the full test sample.

| Test rows | M2v3 (ours) | B2 (prior, widened here) | B1 (prior) | Δ vs B2 (prior, widened here) | Δ vs B1 (prior) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matching training | 0.143778 | 0.149365 | 0.147459 | -0.005587 | -0.003681 |
| No training match | 0.142848 | 0.145908 | 0.145357 | -0.003060 | -0.002509 |
| No match, original mix | 0.142850 | 0.145910 | 0.145359 | -0.003060 | -0.002509 |
| Full test | 0.142859 | 0.145948 | 0.145382 | -0.003089 | -0.002523 |

Including training matches changes the M2v3 (ours) minus B2 (prior, widened here) gap by -0.0000296 and the M2v3 (ours) minus B1 (prior) gap by -0.0000138 nats per jet at that class mix. The advantage remains with training matches removed. This comparison still includes validation matches and within-test copies. It cannot undo exposure during training or selection. [Class breakdown and label controls](reports/reviews/overlap-loss.md)
<!-- END headline -->

![Observed full and filtered test differences with paired intervals and an explicit zero line. Both full-sample rejection intervals in the original resampling calculation touch or cross zero.](assets/figures/paired_intervals.png)

**Reading the scores.** Accuracy counts correct decisions at probability 0.5. ROC AUC measures how often a signal jet ranks above a background jet, giving half credit for ties. Negative log likelihood (NLL) penalizes confident mistakes. NLL(T) uses one temperature fitted to validation scores. R50 and R30 are the reciprocals of the background fractions accepted when retaining 50% and 30% of signal. Small numbers of surviving background jets make these ratios noisy. [Definitions and uncertainty](reports/standardized-methods-review.md) · [Paired results](results/_score_audit.json)

For exact reproduction, see the [tie check for M2v2 (ours, earlier) and the corrected mass alignment for C1b (our input control)](reports/reviews/cpu-metrics.md). The tie convention affects the historical standalone bootstrap at finer precision than the displayed scores. The paired comparisons use half credit. We also [checked the effects of probability rounding and clipping](reports/reviews/score-conventions.md) against the archived predictions. A rounded probability of one half can conceal a small preference for either class.

<!-- BEGIN local -->
| Task, run and method | Params | Accuracy ↑ | AUC ↑ | NLL ↓ | NLL(T) ↓ | R50 ↑ | R30 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Top** · [M2v3 (ours)](results/t1_m2_c3_top_muon_reg_s42.json)<br>Our coupled gates + smooth rest-frame pair bias | 2,327,284 | 94.295% | 0.987298 | 0.142859 | 0.141886 | 573.62 | 2347.84 |
| **Top** · [B2 (prior, widened here)](results/t1_b2_c2_matched_muon_reg_s42.json)<br>Petitjean et al. · L-GATr-slim with our width change | 2,339,042 | 94.168% | 0.986720 | 0.145948 | 0.144969 | 531.35 | 2294.48 |
| **Top** · [B1 (prior)](results/t1_b1_top_muon_reg_s42.json)<br>Petitjean et al. · L-GATr-slim, original width | 2,030,626 | 94.177% | 0.986817 | 0.145382 | 0.144473 | 537.01 | 2148.02 |
| **Top** · [M2v2 (ours, earlier)](results/t1_m2_c2_top_muon_s42.json)<br>Our earlier coupled gates + hard pair floor | 2,327,284 | 94.197% | 0.986742 | 0.146988 | 0.145119 | 487.71 | 1999.15 |
| **Top** · [C2 (prior, adapted here)](results/t1_c2_top_pfn_s42.json)<br>Komiske et al. · PFN with our detector inputs | 57,130 | 91.698% | 0.971725 | 0.204104 | 0.204073 | 94.80 | 302.72 |
| **Top** · [C1a (our label control)](results/t1_c1a_top_shuffled_s42.json)<br>Our shuffled training labels | 2,327,284 | 54.350% | 0.574311 | 0.692786 | 0.687486 | 2.48 | 4.54 |
| **Top** · [C1b (our input control)](results/t1_c1b_top_featshuffle_s42.json)<br>Our permutation of M2v2 (ours, earlier) inputs | 2,327,284 | 49.889% | 0.498575 | 3.192615 | 2.727663 | 1.99 | 3.32 |
| **QG** · [M4a (ours)](results/t1_m4a_qg_exp_muon_reg_s42.json)<br>Our coupled gates + smooth pair bias, with particle ID | 2,327,860 | 84.301% | 0.914528 | 0.370976 | 0.370205 | 41.88 | 105.15 |
| **QG** · [L-GATr-slim (prior)](results/qg_followup/comparison.json)<br>Petitjean et al. · follow-up with particle ID | 2,031,202 | 84.309% | 0.914699 | 0.370019 | 0.369864 | 42.00 | 109.29 |
| **QG** · [Fewer particles](reports/reviews/input-sensitivity.md)<br>Our untrained reference | — | — | 0.839723 | — | — | — | — |

**Experiment reports**  [M2v3 (ours)](reports/experiments/t1_m2_c3_top_muon_reg_s42/experiment.md) · [B2 (prior, widened here)](reports/experiments/t1_b2_c2_matched_muon_reg_s42/experiment.md) · [B1 (prior)](reports/experiments/t1_b1_top_muon_reg_s42/experiment.md) · [M2v2 (ours, earlier)](reports/experiments/t1_m2_c2_top_muon_s42/experiment.md) · [C2 (prior, adapted here)](reports/experiments/t1_c2_top_pfn_s42/experiment.md) · [C1a (our label control)](reports/experiments/t1_c1a_top_shuffled_s42/experiment.md) · [C1b (our input control)](reports/experiments/t1_c1b_top_featshuffle_s42/experiment.md) · [M4a (ours)](reports/experiments/t1_m4a_qg_exp_muon_reg_s42/experiment.md)
<!-- END local -->

C1a (our label control) shuffled training labels. C1b (our input control) permuted whole test jets against the original labels using M2v2 (ours, earlier) weights. The positive class for M4a (ours) is a light quark. Compare its row only with other QG scores. The table retains the original study and identifies the [separate follow-up](#quark-and-gluon-jets-across-simulations). The particle count is an untrained ranking. It supplies no calibrated probabilities or classification threshold.

### What held up, and what failed

<!-- BEGIN checks -->
- **Repeated jets.** 4,692 validation rows matched training. 4,727 test rows matched training and 1,569 matched validation. Removing either kind of test overlap and keeping one copy per remaining input left 396,909 jets. The AUC and log-loss differences persist. In the original 2,000 draws the R50 interval against B2 (prior, widened here) touched zero on the full sample and excluded zero after filtering. See the [larger simulation](reports/reviews/precision.md) for uncertainty in these bounds. Filtering cannot undo development on overlapping data. [Source audit](results/_split_audit.json)
- **C1a (our label control) failed** the registered 0.49–0.51 AUC band with 0.574311 [0.572659, 0.576131]. The training-label permutation had correlation -0.000528 with the original labels. Clean validation-prefix AUC moved from 0.373171 to 0.574382, and the higher value selected the checkpoint. Raw top probabilities spanned 0.49317–0.50905. NLL was 0.692786 versus 0.693147 for a constant half-probability. **C1b (our input control) passed** with 0.498575 [0.496731, 0.500152]. Neither control can certify absence of leakage. [Controls and calibration](reports/experiments/t1_c1a_top_shuffled_s42/experiment.md)
- **Boosts and probes.** M2v3 (ours) had smaller mean relative logit error at γ = 5 than B2 (prior, widened here), B1 (prior) and M2v2 (ours, earlier) but still exceeded the registered FP32 tolerance. Compared with B2 (prior, widened here), a linear model recovered mass and approximate τ₃ better from M2v3 (ours) and particle count worse. [Per-run diagnostics](reports/experiments/t1_m2_c3_top_muon_reg_s42/experiment.md)

| Full Top test | AUC | Δ vs ½ | Control band 0.49–0.51 | NLL ↓ | Δ vs constant |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constant ½ | 0.500000 | 0 | Reference | 0.693147 | 0 |
| C1a (our label control) | 0.574311 | +0.074311 | Fail | 0.692786 | -0.000361 |
| C1b (our input control) | 0.498575 | -0.001425 | Pass | 3.192615 | +2.499467 |
| M2v2 (ours, earlier) · intact inputs | 0.986742 | +0.486742 | Reference for C1b (our input control) | 0.146988 | -0.546159 |
<!-- END checks -->

- **Early ablations.** Our [validation screens](reports/experiments/t1_stage1_screening/experiment.md) disfavored our separate normalization variant and our end-only adaptation of [class attention from Touvron et al.](https://arxiv.org/abs/2103.17239). Removing our pair bias gave mixed results across metrics. The short runs influenced the later design. They cannot decide the registered test-set hypotheses.
- **Generalization.** M4a (ours) trained on the local file split of simulated light-flavor jets. We did not apply our Top model directly to QG. The [simulation follow-up](reports/reviews/qg-comparison.md) is separate. Transfer to other detectors, real data and model performance on JetClass remain untested. [Dataset definitions](docs/datasets.md)
- **Selection and uncertainty.** Later recipes followed earlier test reports. The [registered stage-two tests](reports/preregistration.md) require independent fits that were never completed. The [review](reports/reviews/independent-review.md) evaluates each prediction separately, including the control failure and the limits on causal attribution.

<!-- BEGIN supplement -->
Replayed **8 of 8** archived evaluations from pinned parameters. Of 6,049,000 validation and test predictions, 6,049,000 matched both logits exactly and 0 changed the predicted class. Maximum absolute change in class-one probability 0. These counts include the same jets across runs. On M2v3 (ours), 0/1,024 jets changed decisions under at least one joint FP32 boost, versus 166/1,024 with fixed lab references. On M4a (ours), 0/1,024 jets changed decisions under at least one joint FP32 boost, versus 198/1,024 with fixed lab references. M2v2 (ours, earlier) changed class on 3 distinct jets under joint FP32 boosts. The largest absolute probability change under a joint FP32 boost was 0.176 (M2v2 (ours, earlier)). For the same model the FP64 maximum was 7.902e-08. Stable accuracy can hide both probability drift and offsetting class changes. Numerical agreement on a fixed prefix cannot establish exact symmetry. [Release check](reports/reviews/released-weights.md) · [Follow-up protocol](reports/reviews/validation-control-protocol.md)

Under a joint boost, jet and reference vectors transform together. Keeping the lab references fixed changes the physical comparison. Joint error is mean relative logit error. Fractions count jets changing decision at any tested boost. The last columns compare the largest absolute probability changes at single and double precision on the same jets. Dashes mark unavailable checks.

| Classifier | Joint error · γ=5 ↓ | Joint FP32 | Fixed lab FP32 | Joint FP64 | Max joint Δp (FP32) | Max joint Δp (FP64) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M2v3 (ours) | 0.001694 | 0/1,024 | 166/1,024 | 0/1,024 | 0.011849 | 2.808e-11 |
| B2 (prior, widened here) | 0.019457 | 0/1,024 | 228/1,024 | 0/1,024 | 0.10079 | 1.9549e-10 |
| B1 (prior) | 0.0023567 | 0/1,024 | 243/1,024 | 0/1,024 | 0.013893 | 4.5982e-11 |
| M2v2 (ours, earlier) | 0.029415 | 3/1,024 | 262/1,024 | 0/1,024 | 0.17597 | 7.9023e-08 |
| M4a (ours) | 0.013241 | 0/1,024 | 198/1,024 | 0/1,024 | 0.055715 | 2.4119e-10 |
| L-GATr-slim (prior) · QG | 0.026872 | 2/1,024 | 272/1,024 | 0/1,024 | 0.071254 | 4.6612e-10 |

Validation-only controls have 9 of 9 fits frozen and 9 assessments complete. At training seed 42, 5/5 final AUCs on B fell outside [0.49, 0.51] (range 0.4212 to 0.6489). At permutation seed 1337, 5/5 final AUCs on B fell outside [0.49, 0.51] (range 0.3166 to 0.5810). A selected the earlier state in 6/9 fits. Among these, selection raised B AUC in 6, lowered it in 0 and left it unchanged in 0. Out-of-band ranking recurred with a different shuffled target assignment and the same initialization and input order. The two groups share the first fit. The original C1a (our label control) failure stands.

On the first optimizer batch, only the shuffled labels matched both logged loss and gradient norm within tolerance in 9/9 fits. Both assignments matched in 0, and the shuffled targets missed at least one tolerance in 0. Replaying the released states on A and B reproduced both logits exactly for 1,728,000 of 1,728,000 predictions with 0 class changes. Jets recur across states. This check cannot certify the targets of every update or the historical fit. [Validation control study](reports/reviews/validation-controls.md)

![AUC at three states on validation jets outside checkpoint selection. Intervals condition on the trained models.](assets/figures/validation_controls.png)

### Why can shuffled training labels still yield a ranking?

On validation panel B, for 9 of 9 final shuffled-training-label controls, reassigning evaluation labels within mass and particle-count bins gave an average AUC closer to the observed AUC than the unrestricted mean of 0.5. Observed minus expected AUC ranged from -0.010088 to +0.023323. C1a (our label control) still scored 0.573954 against a joint-bin mean of 0.544775 on B. The remaining gap has no unique explanation. This post hoc check cannot rule out leakage. [All assignments and checks](reports/reviews/control-ranking.md)

![Observed and expected AUC on validation panel B under restricted label permutations](assets/figures/rank_reference.png)

Each row uses the same validation B jets. **A chose** gives the B score of the model selected on a separate panel A. **Fixed final** ignores selection. **Joint mean** keeps the observed label counts in each mass and particle-count bin. AUC of ½ is the expected ranking under unrestricted random assignment. A successful negative control should be close to that value.

| Validation B | Untrained AUC | A chose | Fixed final | Final − ½ | Joint mean | Final − joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Our control 1 | 0.36092 | 0.43210 | 0.43210 | -0.06790 | 0.44124 | -0.00913 |
| Our control 2 | 0.36092 | 0.64859 | 0.64859 | +0.14859 | 0.62527 | +0.02332 |
| Our control 3 | 0.36092 | 0.64886 | 0.64886 | +0.14886 | 0.64076 | +0.00810 |
| Our control 4 | 0.36092 | 0.73705 | 0.61259 | +0.11259 | 0.62268 | -0.01009 |
| Our control 5 | 0.36092 | 0.69794 | 0.42119 | -0.07881 | 0.42917 | -0.00799 |
| Our control 6 | 0.30411 | 0.60095 | 0.35335 | -0.14665 | 0.35746 | -0.00411 |
| Our control 7 | 0.67908 | 0.59077 | 0.58102 | +0.08102 | 0.58963 | -0.00861 |
| Our control 8 | 0.70193 | 0.60796 | 0.31661 | -0.18339 | 0.31925 | -0.00264 |
| Our control 9 | 0.33677 | 0.67188 | 0.40701 | -0.09299 | 0.40994 | -0.00293 |

### Ranking at similar mass and particle count

On filtered Top jets, proximity to the reference top mass alone gives AUC 0.9273. Comparing signal and background within the same 10 GeV mass and five-particle count bins gives 0.9314 for M2v3 (ours) and 0.9280 for B2 (prior, widened here). The paired difference is 0.003389 [0.002743, 0.004036] (approximate conditional 95% interval). The required class support leaves 57,280/198,384 background and 193,283/198,525 signal jets. This post hoc comparison changes the population and leaves finer variation within bins. It cannot isolate a mechanism. [Methods and all strata](reports/reviews/input-sensitivity.md)

| Filtered test | AUC ↑ | Ranking without training | Reference score | Δ AUC |
| --- | ---: | ---: | ---: | ---: |
| M2v3 (ours) | 0.987294 | Nearer the reference top mass | 0.927265 | +0.060029 |
| B2 (prior, widened here) | 0.986724 | Nearer the reference top mass | 0.927265 | +0.059460 |
| B1 (prior) | 0.986818 | Nearer the reference top mass | 0.927265 | +0.059553 |
| M2v2 (ours, earlier) | 0.986719 | Nearer the reference top mass | 0.927265 | +0.059454 |
| C2 (prior, adapted here) | 0.971697 | Nearer the reference top mass | 0.927265 | +0.044432 |
| M4a (ours) | 0.914528 | Fewer particles | 0.839723 | +0.074805 |
| L-GATr-slim (prior) | 0.914699 | Fewer particles | 0.839723 | +0.074976 |

![Pooled and within-bin AUC with common support and conditional intervals](assets/figures/conditional_auc.png)

### Which jet properties can a linear model read out?

On 2,000 Top and 2,000 QG test jets, the rank correlations between local and [FastJet (Cacciari et al.)](https://arxiv.org/abs/1111.6097) versions of [Thaler & Van Tilburg’s τ₃/τ₂](https://arxiv.org/abs/1011.2268) were 0.8796 and 0.5751. These observables are sensitive to the definition. Fixed-penalty and control readouts are available for 6 of 6 original taggers with probes.

After excluding repeated jets and matches to earlier splits, a standard [ridge regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) on M2v3 (ours) features gave test R² 0.9785 for mass versus 0.9748 from B2 (prior, widened here) (9,839 jets). For τ₃/τ₂ (1,987 jets), R² was 0.5897 versus 0.6107 using local axes and 0.6152 versus 0.6460 using exclusive kₜ axes from [Cacciari et al.’s FastJet](https://arxiv.org/abs/1111.6097). For M2v3 (ours) on this last target, permuting validation targets gave -0.0347 and predicting their mean gave -0.0007. Negative R² means greater squared error than predicting the test mean. The two definitions have different target variances. Recovering a property from features cannot establish that it drives classification.

For M2v3 (ours), mass R² was 0.9785 versus 0.0245 after shuffling the validation targets. Of 2,000 further shuffles, 601 gave positive test R² and 88 reached or exceeded that first shuffled value. For B2 (prior, widened here), mass R² was 0.9748 versus 0.0249 after shuffling the validation targets. Of 2,000 further shuffles, 585 gave positive test R² and 76 reached or exceeded that first shuffled value. These counts describe the effect of reassigning validation targets. They cannot establish that the classification experiment is free of leakage. [Targets and controls](reports/reviews/probe-sensitivity.md)

The first three columns use the original prefixes and validation-selected ridge penalty. The next three use retained rows and fixed penalty one. **Shuffled** and **Mean** are our controls for the same FastJet ratio. Compare within each target and task. Dashes indicate missing checks.

| Test R² ↑ | Original mass | Count | Approx. τ₃ | Retained mass | Local τ₃/τ₂ | FastJet τ₃/τ₂ | Shuffled | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2v3 (ours) | 0.9785 | 0.9442 | 0.8537 | 0.9785 | 0.5897 | 0.6152 | -0.0347 | -0.0007 |
| B2 (prior, widened here) | 0.9750 | 0.9493 | 0.8281 | 0.9748 | 0.6107 | 0.6460 | 0.0072 | -0.0007 |
| B1 (prior) | 0.9669 | 0.9421 | 0.8454 | 0.9669 | 0.6167 | 0.6395 | 0.0223 | -0.0007 |
| M2v2 (ours, earlier) | 0.9214 | 0.8056 | 0.7138 | 0.9214 | 0.5417 | 0.5745 | -0.0250 | -0.0007 |
| C2 (prior, adapted here) | 0.9685 | 0.8925 | 0.7276 | 0.9681 | 0.4055 | 0.4506 | -0.0095 | -0.0007 |
| M4a (ours) | 0.8896 | 0.9398 | 0.8811 | 0.8896 | 0.2279 | 0.2096 | -0.0809 | -9.47e-06 |
| L-GATr-slim (prior) · QG | 0.8862 | 0.9543 | 0.8713 | 0.8862 | 0.2184 | 0.1937 | -0.0851 | -9.47e-06 |

**Which properties are easier to read out?** We fit the same [scikit-learn ridge regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) to each representation on the retained validation rows, with penalty one. Higher test R² is better. Bold marks the better point estimate. Each interval below resamples the same test jets for both models. It omits refitting and training variation. [All properties and matched comparisons](reports/reviews/paired-readouts.md)

| Top · R² ↑ | Jets | M2v3 (ours) | B2 (prior, widened here) | Left − right | Paired 95% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mass | 9,839 | **0.978491** | 0.974803 | +0.003688 | [+0.002249, +0.004925] |
| Count | 9,839 | 0.944177 | **0.949069** | -0.004892 | [-0.007368, -0.002401] |
| Local τ₃ | 1,987 | **0.852172** | 0.829388 | +0.022785 | [+0.010377, +0.035690] |
| Local τ₃/τ₂ | 1,987 | 0.589700 | **0.610695** | -0.020995 | [-0.038383, -0.002384] |
| FastJet τ₃/τ₂ | 1,987 | 0.615171 | **0.646040** | -0.030869 | [-0.047006, -0.014368] |

| QG · R² ↑ | Jets | M4a (ours) | L-GATr-slim (prior) | Left − right | Paired 95% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mass | 10,000 | **0.889649** | 0.886193 | +0.003456 | [-0.001569, +0.008231] |
| Count | 10,000 | 0.939807 | **0.954366** | -0.014559 | [-0.016877, -0.012123] |
| Local τ₃ | 2,000 | **0.880632** | 0.871344 | +0.009288 | [-0.000226, +0.019452] |
| Local τ₃/τ₂ | 2,000 | **0.227918** | 0.218376 | +0.009542 | [-0.021393, +0.040566] |
| FastJet τ₃/τ₂ | 2,000 | **0.209585** | 0.193700 | +0.015886 | [-0.019009, +0.050606] |

![Test R² with conditional intervals for mass and two definitions of the substructure ratio, including permuted targets and mean predictions](assets/figures/probe_controls.png)

### What happens if an added component is switched off?

Validation-only interventions cover 4 of 4 eligible classifiers. M2v3 (ours) used 397,494 retained validation jets. Turning off each addition separately changed raw log loss by Pair +0.684683, S→V +0.000666, V→S +0.861490 nats per jet. Positive changes mean worse predictions. Removing all three changed 203,780 class decisions. At the same zero logit-difference cut the edited network predicted class one on 0 of 397,494 jets, with AUC 0.900184. Pair is the additive attention bias. S→V and V→S are the extra scalar-to-vector and vector-to-scalar projections. These changes test reliance by fitted networks. Training with the component absent could give different results. [All edits and checks](reports/reviews/ablations.md)

Each row compares a fitted model with itself. Positive loss changes in parentheses favor the intact model. The last columns compare it with all three additions removed.

| Validation | Intact NLL ↓ | Pair off (Δ) | S→V off (Δ) | V→S off (Δ) | All off (Δ) | AUC · intact → all off | Positive calls · intact → all off |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2v3 (ours) | 0.145651 | 0.830334 (+0.68468) | 0.146316 (+0.00066572) | 1.00714 (+0.86149) | 2.20121 (+2.0556) | 0.986769 → 0.900184 | 203,780 → 0 |
| M2v2 (ours, earlier) | 0.149828 | 0.558085 (+0.40826) | 0.158599 (+0.0087706) | 0.681057 (+0.53123) | 3.35677 (+3.2069) | 0.986229 → 0.786483 | 203,823 → 0 |
| C1a (our label control) | 0.692786 | 0.692785 (-1.1336e-06) | 0.69277 (-1.565e-05) | 0.692743 (-4.3365e-05) | 0.692752 (-3.4602e-05) | 0.573645 → 0.584487 | 320,545 → 360,621 |
| M4a (ours) | 0.372919 | 0.513944 (+0.14103) | 0.376162 (+0.0032429) | 0.483546 (+0.11063) | 0.643131 (+0.27021) | 0.913598 → 0.841498 | 96,671 → 37,186 |

![Changes in raw validation loss after removing or halving a contribution. Each panel has its own marked scale.](assets/figures/ablation.png)

### Quark and gluon jets across simulations

We compare M4a (ours) with a new fit of Petitjean et al.’s L-GATr-slim (prior) on Pythia. Both use the same particle identity inputs. Herwig tests the frozen weights, temperatures and validation thresholds on a different simulation. [QG comparison, inputs and assumptions](reports/reviews/qg-comparison.md)

The validation rule selected the largest AUC at a scheduled checkpoint. Hours cover the recorded fits. Separate attempts add cost. [Original logs](results/_provenance.json) · [Fit record](results/qg_followup/fit.json) · [Interrupted prefix](reports/reviews/qg-precheckpoint.md)

| Pythia fit | Parameters | Validation jets | Chosen update | Validation AUC ↑ | Hours ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| M4a (ours) | 2,327,860 | 64,000 | 90,000 | 0.913308 | 5.890 |
| L-GATr-slim (prior) | 2,031,202 | 64,000 | 95,000 | 0.913104 | 4.285 |

#### Pythia test

Bold marks the better point estimate. Each interval compares the same QG jets. The [extra Brier and ECE ranges](reports/reviews/paired-diagnostics-plan.md) use the same draws. ECE spread is descriptive because binning can bias calibration estimates.

| Metric | M4a (ours) | L-GATr-slim (prior) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | 84.301% | **84.309%** | -0.008 pp | [-0.076 pp, +0.058 pp] | Unresolved |
| AUC ↑ | 0.914528 | **0.914699** | -0.000171 | [-0.000372, +0.000013] | Unresolved |
| NLL ↓ | 0.370976 | **0.370019** | +0.000957 | [+0.000538, +0.001411] | L-GATr-slim (prior) |
| NLL(T) ↓ | 0.370205 | **0.369864** | +0.000341 | [-0.000046, +0.000752] | Unresolved |
| R50 ↑ | 41.88 | **42.00** | -0.12 | [-0.96, +0.71] | Unresolved |
| R30 ↑ | 105.15 | **109.29** | -4.14 | [-7.72, -0.56] | L-GATr-slim (prior) |
| Brier ↓ | 0.114686 | **0.114503** | +0.000182 | [+0.000020, +0.000351] | L-GATr-slim (prior) |
| ECE ↓ | 0.011986 | **0.006288** | +0.005698 | [+0.004773, +0.006229] | Descriptive |
| ECE(T) ↓ | 0.003101 | **0.002675** | +0.000427 | [-0.001022, +0.001501] | Descriptive |

Mean raw loss by true class, in nats per jet. The two classes have equal weight in the overall result. These are descriptive breakdowns. [Paired predictions and scores](results/qg_followup/comparison.json)

| Class | M4a (ours) | L-GATr-slim (prior) | Left − right | Lower loss |
| --- | ---: | ---: | ---: | ---: |
| Gluon | 0.355200 | 0.356410 | -0.001210 | M4a (ours) |
| Quark | 0.386752 | 0.383627 | +0.003125 | L-GATr-slim (prior) |

#### Herwig test with frozen Pythia weights

| Metric | M4a (ours) | L-GATr-slim (prior) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **71.376%** | 71.310% | +0.066 pp | [-0.019 pp, +0.145 pp] | Unresolved |
| AUC ↑ | 0.809190 | **0.809370** | -0.000181 | [-0.000499, +0.000122] | Unresolved |
| NLL ↓ | 0.610429 | **0.603566** | +0.006863 | [+0.006260, +0.007466] | L-GATr-slim (prior) |
| NLL(T) ↓ | **0.596302** | 0.596615 | -0.000314 | [-0.000882, +0.000255] | Unresolved |
| R50 ↑ | 12.92 | **12.93** | -0.01 | [-0.18, +0.13] | Unresolved |
| R30 ↑ | 39.11 | **39.79** | -0.68 | [-1.62, +0.16] | Unresolved |
| Brier ↓ | 0.200418 | **0.199314** | +0.001105 | [+0.000897, +0.001321] | L-GATr-slim (prior) |
| ECE ↓ | 0.102902 | **0.098744** | +0.004158 | [+0.003560, +0.005187] | Descriptive |
| ECE(T) ↓ | **0.091409** | 0.092838 | -0.001429 | [-0.002046, -0.000424] | Descriptive |

Mean raw loss by true class, in nats per jet. [Frozen predictions and scores](results/qg_followup/generator_slim.json)

| Class | M4a (ours) | L-GATr-slim (prior) | Left − right | Lower loss |
| --- | ---: | ---: | ---: | ---: |
| Gluon | 0.826945 | 0.817734 | +0.009212 | L-GATr-slim (prior) |
| Quark | 0.393913 | 0.389398 | +0.004515 | L-GATr-slim (prior) |

<a id="same-models-on-independently-simulated-jets"></a>

#### Same models on Pythia and Herwig jets

The change subtracts Pythia from Herwig. Lower NLL and higher AUC are better. Within a simulation, the models use the same jets. The calculation assumes independence across simulations. Event identifiers are unavailable to verify independence.

| Fit | Measure | Pythia | Herwig | Change and 95% interval |
| --- | ---: | ---: | ---: | ---: |
| M4a (ours) | NLL | 0.370976 | 0.610429 | +0.239453 [+0.234955, +0.243910] |
| M4a (ours) | AUC | 0.914528 | 0.809190 | -0.105338 [-0.107603, -0.103042] |
| L-GATr-slim (prior) | NLL | 0.370019 | 0.603566 | +0.233547 [+0.229268, +0.237904] |
| L-GATr-slim (prior) | AUC | 0.914699 | 0.809370 | -0.105329 [-0.107605, -0.103069] |

Each cut is a fixed quark minus gluon logit threshold chosen on Pythia validation jets. At a similar quark pass rate, fewer passing gluons are better. The actual quark pass rates can change, so the two columns must be read together. [Pass counts and Wilson intervals](reports/reviews/qg-comparison.md)

| Fit | Target | Cut | Quarks · Pythia | Quarks · Herwig | Gluons · Pythia | Gluons · Herwig |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M4a (ours) | 50% | 2.40134 | 49.427% | 48.690% | 2.330% | 7.208% |
| M4a (ours) | 30% | 3.20742 | 29.699% | 28.985% | 0.931% | 2.413% |
| L-GATr-slim (prior) | 50% | 2.31657 | 49.482% | 48.888% | 2.314% | 7.302% |
| L-GATr-slim (prior) | 30% | 3.11769 | 29.652% | 29.509% | 0.904% | 2.445% |

**Pythia examples.** Raw quark probabilities for the same simulated jets. Larger favors a true quark, smaller a true gluon.

| Source row | Simulation label | Constituents | Mass (GeV) | M4a (ours) P(quark) | L-GATr-slim (prior) P(quark) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Gluon | 79 | 81.79 | 0.111548 | 0.166433 |
| 1 | Quark | 41 | 56.47 | 0.753012 | 0.751735 |
| 3 | Gluon | 56 | 53.85 | 0.539892 | 0.323182 |
| 2 | Quark | 19 | 9.82 | 0.978045 | 0.970090 |
| 5 | Gluon | 59 | 51.11 | 0.034447 | 0.033633 |
| 4 | Quark | 37 | 26.82 | 0.924976 | 0.941377 |
| 7 | Gluon | 80 | 59.70 | 0.048155 | 0.069977 |
| 6 | Quark | 31 | 87.68 | 0.058178 | 0.063510 |

**Herwig examples.** Raw quark probabilities for the same simulated jets. Larger favors a true quark, smaller a true gluon.

| Source row | Simulation label | Constituents | Mass (GeV) | M4a (ours) P(quark) | L-GATr-slim (prior) P(quark) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Quark | 36 | 77.08 | 0.847539 | 0.857164 |
| 1 | Quark | 17 | 8.62 | 0.961154 | 0.971071 |
| 2 | Quark | 26 | 34.14 | 0.803634 | 0.840260 |
| 3 | Quark | 61 | 79.50 | 0.710503 | 0.743111 |
| 4 | Gluon | 29 | 26.71 | 0.894773 | 0.906638 |
| 7 | Gluon | 50 | 32.52 | 0.339717 | 0.365249 |
| 9 | Gluon | 51 | 69.29 | 0.474639 | 0.432136 |
| 13 | Gluon | 39 | 61.47 | 0.835128 | 0.829036 |

![Constituent counts for quark and gluon jets from each simulation](assets/figures/qg_counts.png)

![Training histories and validation choices on Pythia](assets/figures/qg_fit.png)

![Fixed classifiers and transfer of validation thresholds](assets/figures/qg_transfer.png)

### Early Top training in matched seed blocks

We modified [Petitjean et al.’s L-GATr-slim](https://arxiv.org/abs/2512.17011) for M2v3 (ours). Can it learn a substitute if a component is unavailable throughout training? In our [matched fits](reports/reviews/early-factorial-plan.md) the first digit turns our extra scalar–vector coupling on or off. The second does the same for our pair bias. Our control (00) masks both additions in the same code. It retains their parameter arrays and differs from a standalone fit of the prior architecture.

Within a seed all fits start from the same weights and see the same 320,000 training jets in the same order. At update 2,500 we measure raw log loss on the same 32,000 validation jets. Lower is better. Parentheses show changes from our control (00) in the same row. A negative change in loss favors the additions. Bold marks the best point estimate in a complete row with unequal results.

| Seed · loss ↓ | 11 both (ours) | 00 neither (our control) | 10 coupling (ours) | 01 pair bias (ours) |
| --- | ---: | ---: | ---: | ---: |
| 1491883002 | 0.175161<br>(+0.000087) | **0.175074** | 0.176587<br>(+0.001513) | 0.177830<br>(+0.002756) |
| 1592698377 | **0.173259**<br>(−0.008407) | 0.181666 | 0.179425<br>(−0.002241) | 0.179012<br>(−0.002654) |
| 15324323 | 0.185734<br>(+0.002960) | **0.182774** | 0.186511<br>(+0.003737) | 0.188807<br>(+0.006033) |
| 2147167773 | 0.175214<br>(+0.001533) | 0.173682 | **0.172432**<br>(−0.001250) | 0.177749<br>(+0.004067) |
| 1403467358 | 0.176364<br>(−0.002035) | 0.178399 | **0.176254**<br>(−0.002144) | 0.178686<br>(+0.000287) |
| 1785332468 | 0.175290<br>(+0.000396) | **0.174894** | 0.175624<br>(+0.000730) | 0.178626<br>(+0.003732) |
| 1121982622 | 0.174464<br>(−0.000896) | 0.175360 | **0.171832**<br>(−0.003528) | 0.184685<br>(+0.009325) |
| 1285844343 | **0.171490**<br>(−0.003730) | 0.175220 | 0.172281<br>(−0.002939) | 0.182299<br>(+0.007079) |

Means over 8 complete seed blocks only. Arrows mark the preferred direction. Accuracy changes are percentage points. Time includes loading through the validation endpoint. Only raw log loss enters the planned tests.

| Mean | 11 both (ours) | 00 neither (our control) | 10 coupling (ours) | 01 pair bias (ours) |
| --- | ---: | ---: | ---: | ---: |
| NLL ↓ | **0.175872**<br>(−0.001262) | 0.177133 | 0.176368<br>(−0.000765) | 0.180962<br>(+0.003828) |
| Accuracy ↑ | **92.934%**<br>(+0.079 pp) | 92.855% | 92.918%<br>(+0.062 pp) | 92.722%<br>(−0.133 pp) |
| AUC ↑ | 0.980508<br>(+0.000160) | 0.980348 | **0.980508**<br>(+0.000161) | 0.979455<br>(−0.000893) |
| R50 ↑ | 201.66<br>(−0.64) | 202.29 | **205.08**<br>(+2.79) | 185.91<br>(−16.38) |
| R30 ↑ | **635.45**<br>(+10.98) | 624.47 | 570.18<br>(−54.30) | 549.93<br>(−74.54) |
| ECE ↓ | 0.008038<br>(+0.001050) | **0.006988** | 0.009576<br>(+0.002588) | 0.009789<br>(+0.002801) |
| Time ↓ | 0.246 h<br>(+0.002 h) | **0.244 h** | 0.245 h<br>(+0.001 h) | 0.245 h<br>(+0.001 h) |

**Do the comparisons change if we exclude repeated signal momenta?** Original panel 32,000 jets (15,650 QCD, 16,350 top). Stricter panel 31,675 jets (15,650 QCD, 16,025 top). We drop 299 signal jets matching a stored top four-momentum in training and 26 first seen in earlier validation rows. Only signal has this key. Difficulty and class balance can change. We re-score the same predictions without refitting. [Subset and per-seed results](reports/reviews/early-factorial.md#repeated-signal-momenta)

Mean loss over the same complete blocks, with differences from our control in parentheses.

| Loss ↓ | 11 both (ours) | 00 neither (our control) | 10 coupling (ours) | 01 pair bias (ours) |
| --- | ---: | ---: | ---: | ---: |
| Original | **0.175872**<br>(−0.001262) | 0.177133 | 0.176368<br>(−0.000765) | 0.180962<br>(+0.003828) |
| Stricter | **0.176212**<br>(−0.001333) | 0.177545 | 0.176783<br>(−0.000762) | 0.181346<br>(+0.003801) |

No mean changes sign on the stricter panel. This does not establish equivalence.

The tests compare each of our additions with it disabled, averaging equally over the two settings of the other. The interaction measures how much the effect of our coupling changes when our pair bias is on. The simple differences from our control above are descriptive. [All fits, effects and limitations](reports/reviews/early-factorial.md) · [Run matrix](reports/runs.md#early-top-training-in-matched-seed-blocks)

**Early Top training.** 32/32 fits at 2,500 updates, 8 complete seed blocks. The design varies two components during training. The endpoint is validation loss in nats per jet. Lower is better. Our coupling (−0.002928 mean, 7/8 negative among non-ties, Holm p = 0.1406) — direction unresolved. Our pair bias (+0.001666 mean, 1/8 negative among non-ties, Holm p = 0.1406) — direction unresolved, and the mean contradicts the predicted reduction. Interaction (−0.004325 mean, 8/8 negative among non-ties, Holm p = 0.02344) — negative interaction. No mean changes sign on the stricter panel. This does not establish equivalence. The sign tests address consistency across seeds on fixed data. These short fits cannot establish a gain after full training or settle the original hypotheses.

![Early Top training loss and validation endpoints for every observed arm](assets/figures/early_top.png)

Replaying 32 released Top fits reproduced both logits exactly for 1,024,000 of 1,024,000 predictions on the same 32,000 validation jets. 0 decisions changed. [Saved and restored scores](reports/reviews/early-factorial.md#release-verification)
<!-- END supplement -->

### Curves, uncertainty and physical diagnostics

![Our extensions and local fits of the prior architecture. Logged validation cross-entropy on Top and validation AUC on QG. A cross ends the first attempt at a repeated step. A ring marks where our main Top run restarted. The paused QG baseline stops at its last validation.](assets/figures/training_curves.png)

M2v2 (ours, earlier) resumed from a checkpoint and reached the same update twice. The cross and dot at that step show the two attempts. The open ring marks the restart of M2v3 (ours). [Both measurements and the learning-rate checks](reports/reviews/training-records.md) preserve their order.

<!-- BEGIN trajectories -->
| Fit | Logged validation steps | First → last loss ↓ | Lowest logged loss | Best AUC step | AUC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| M2v3 (ours) | 5,000 → 100,000 | 0.16582 → 0.14769 | 0.14735 | 100,000 | 0.986337 |
| B2 (prior, widened here) | 5,000 → 100,000 | 0.17480 → 0.15035 | 0.15035 | 100,000 | 0.985839 |
| B1 (prior) | 5,000 → 100,000 | 0.17410 → 0.15032 | 0.14978 | 95,000 | 0.985937 |
| M2v2 (ours, earlier) | 5,000 → 100,000 | 0.16135 → 0.16459 | 0.14930 | 75,000 | 0.985927 |
| M4a (ours) | 5,000 → 100,000 | 0.39119 → 0.37334 | 0.37279 | 90,000 | 0.913308 |
| B5a (prior, paused) | 5,000 → 40,000 | 0.40654 → 0.38208 | 0.38145 | 35,000 | 0.910177 |
| L-GATr-slim (prior) · QG | 5,000 → 100,000 | 0.40654 → 0.37366 | 0.37317 | 95,000 | 0.913104 |
<!-- END trajectories -->

Validation loss for M2v2 (ours, earlier) rose late in training. That pattern is consistent with overfitting. It cannot establish memorization or assign the change to weight decay. The [log extract](results/_provenance.json) includes restarts and the [interactive explorer](https://burnycoder.github.io/collider-physics-machine-learning/) also shows individual training-loss samples. We used standard supervised [cross-entropy](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html). There is no reinforcement-learning reward curve.

![Top rejection, with one-seed jet bootstrap intervals for local fits and separate markers for values and spreads reported in papers.](assets/figures/leaderboard_comparison.png)

![Quark–gluon rejection on a different task. Published points use their own inputs, splits and training recipes.](assets/figures/qg_exp_comparison.png)

<!-- BEGIN diagnostics -->
| Run | Brier ↓ | T | ECE ↓ | ECE(T) ↓ | dCor ± SE ↓ | JSD ↓ | Window R50 ↑ | Window R30 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2v3 (ours) | 0.04218 | 1.12683 | 0.00759 | 0.00143 | 0.6644 ± 0.0025 | 0.6397 | 108.52 | 474.54 |
| B2 (prior, widened here) | 0.04311 | 1.12464 | 0.00743 | 0.00139 | 0.6757 ± 0.0026 | 0.6498 | 104.86 | 399.97 |
| B1 (prior) | 0.04298 | 1.12028 | 0.00707 | 0.00117 | 0.6723 ± 0.0025 | 0.6424 | 106.05 | 417.88 |
| M2v2 (ours, earlier) | 0.04299 | 1.17931 | 0.00775 | 0.00255 | 0.6692 ± 0.0026 | 0.6383 | 95.56 | 399.97 |
| C2 (prior, adapted here) | 0.06136 | 1.02902 | 0.00146 | 0.00134 | 0.7975 ± 0.0018 | 0.6529 | 17.79 | 54.26 |
| C1a (our label control) | 0.24982 | 0.03259 | 0.04218 | 0.00484 | 0.0757 ± 0.0025 | 0.0016 | 2.56 | 4.87 |
| C1b (our input control) | 0.46417 | 1.17931 | 0.45064 | 0.44092 | — | — | — | — |
| M4a (ours) | 0.11469 | 1.07839 | 0.01199 | 0.00310 | 0.2052 ± 0.0035 | 0.3088 | 30.22 | 89.47 |
| L-GATr-slim (prior) · QG | 0.11450 | 1.03921 | 0.00629 | 0.00267 | 0.2061 ± 0.0034 | 0.3014 | 30.74 | 89.60 |
<!-- END diagnostics -->

The binary Brier score is the mean squared error of the signal probability. We use [Guo et al.’s calibration approach](https://proceedings.mlr.press/v70/guo17a.html). Expected calibration error (ECE) compares confidence to accuracy in bins. Lower is better for both. Background distance correlation (dCor) compares mass and raw signal probability on a random subsample. SE denotes the block jackknife standard error. Jensen–Shannon divergence (JSD) compares the inclusive background mass histogram with the histogram after a score cut. [The histogram range excludes some jets that passed the cut](reports/reviews/score-conventions.md#which-jets-enter-the-mass-histograms). A high rejection score can coexist with substantial mass distortion. Window columns recompute rejection inside a restricted mass range. C1b (our input control) mixes input classes by design, so its physical diagnostics are omitted here. [Definitions](reports/standardized-methods-review.md) · [Code](src/collider_ml/evaluation/diagnostics.py) · [Corrected C1b (our input control) alignment](reports/experiments/t1_c1b_top_featshuffle_s42/experiment.md)

## What the models see

![Eight simulated Top jets. Each panel gives the truth label, mass, transverse momentum, multiplicity and top probabilities from our model, two local fits of prior methods and our label control.](assets/figures/sample_jets_comparison.png)

Each dot shows a constituent relative to its jet in pseudorapidity (an angular coordinate along the beam) and azimuth (angle around the beam). Larger dots carry more transverse momentum, the momentum perpendicular to the beam. The display stores up to the first 40 particles, while N counts all retained particles. These are the lowest-index jets in each class, chosen for illustration. Numbers are raw probabilities of **top**, rounded for display. A printed zero can represent a small positive value. [Example extraction](src/collider_ml/training/trainer.py)

**Bold** marks the probability closest to the true label among the five models trained with the correct labels. For background, a smaller top probability is better. These rows illustrate individual predictions and cannot rank the models reliably.

<!-- BEGIN examples -->
| Test row | Truth | N | pT (GeV) | Mass (GeV) | M2v3 (ours) | B2 (prior, widened here) | B1 (prior) | M2v2 (ours, earlier) | C2 (prior, adapted here) | C1a (our label control) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | 17 | 604.31 | 73.59 | 0.0001 | 0.0001 | **0.0001** | 0.0001 | 0.0002 | 0.5022 |
| 30 | Top | 38 | 551.76 | 165.97 | 0.9998 | 0.9999 | 0.9999 | **1.0000** | 0.9906 | 0.5049 |
| 1 | QCD | 61 | 564.02 | 113.15 | 0.0083 | 0.0095 | **0.0068** | 0.0068 | 0.0093 | 0.5014 |
| 31 | Top | 45 | 636.02 | 179.94 | 0.9986 | 0.9977 | 0.9987 | **0.9997** | 0.9856 | 0.5010 |
| 2 | QCD | 45 | 646.01 | 71.6 | 0.0001 | 0.0002 | 0.0002 | 0.0002 | **0.0000** | 0.5000 |
| 32 | Top | 51 | 646.02 | 175.64 | 0.9993 | 0.9981 | 0.9988 | **0.9996** | 0.9973 | 0.5003 |
| 3 | QCD | 74 | 577.56 | 150.7 | 0.3429 | 0.2961 | 0.3215 | **0.2931** | 0.3335 | 0.5007 |
| 33 | Top | 41 | 566.76 | 170.22 | 0.9813 | 0.9865 | 0.9829 | **0.9996** | 0.9975 | 0.5023 |
<!-- END examples -->

C1b (our input control) sees different inputs. Its [examples](results/t1_c1b_top_featshuffle_s42.json) retain the original target labels for the negative control. The [explorer](https://burnycoder.github.io/collider-physics-machine-learning/) shows the original runs, including M4a (ours) trained separately on QG.

## How it works

### Intuition

A particle’s energy and direction depend on the observer. The mass reconstructed from the combined four-momentum does not change under a Lorentz transformation. With a well-defined jet rest frame, pairs can be compared there without choosing an arbitrary viewing direction. Our network gets pairwise measurements and can learn which ones to emphasize. Both their usefulness and numerical stability need testing. [Lorentz geometry](docs/architecture.md) · [Dreyer, Salam & Soyez on the Lund jet plane](https://arxiv.org/abs/1807.04758)

### For machine-learning readers

[Petitjean et al.’s backbone](https://github.com/heidelberg-hepml/lgatr) carries four-vectors and scalar features. In a [gated linear unit (GLU) from Dauphin et al.](https://arxiv.org/abs/1612.08083), a learned function regulates another feature. Our coupled block lets scalars regulate the vector gate and returns invariant vector products to the scalar output. Our pair network maps particle-pair observables to attention biases. The added output weights start at zero. This preserves the initial function under [matched weights and settings](tests/test_scientific_contract.py). Training can change the new paths. We build on the pairwise-attention idea of [Qu, Li & Qian’s Particle Transformer (ParT)](https://arxiv.org/abs/2202.03772), with a different frame and feature map. We claim the specific design and its evaluation here, without a priority claim for the individual ideas.

![The prior embedding and joint attention, our pair bias and coupled gates, training and evaluation. Our proposed adaptation of an existing pretrained network is deferred.](assets/figures/architecture_diagram.png)

```mermaid
flowchart TD
    D["Simulated jets and labels"] --> T["Top four-momenta and reference tokens"]
    D --> Q["QG four-momenta, ID and charge"]
    T --> S["Petitjean et al. · L-GATr-slim<br/>B1 (prior) and B2 (prior, widened here)"]
    T --> P["Komiske et al. · PFN<br/>C2 (prior, adapted here)"]
    T --> A["M2v3 (ours) and M2v2 (ours, earlier)"]
    Q --> G["M4a (ours) trained from scratch"]
    Q --> FQ["Petitjean et al. · L-GATr-slim<br/>Fresh local fit"]
    Q -.-> PQ["B5a (prior, paused)"]
    subgraph E["Our extensions to the prior backbone"]
        J["Retained particles"] --> R["Our rest-frame pair measurements"]
        R --> B["Our shared pair network and per-head bias"]
        J --> N["Prior joint normalization and attention"]
        B --> N
        N --> C["Our coupled vector and scalar gates"]
        C --> O["Prior global scalar readout"]
    end
    A --> J
    G --> J
    FQ --> V
    S --> V["Validation selection and temperature"]
    P --> V
    O --> V
    V --> F["Full test scores and overlap sensitivity"]
    F --> U["Paired intervals, mass, probe and boost diagnostics"]
    U --> W["Paper, figures, model cards and explorer"]
    D -.-> H["Bhimji et al. · OmniLearned<br/>Our proposed reflections and fusion"]
```

### For collider and equivariance researchers

Our Top transformers use the $(+,-,-,-)$ metric, particle four-momenta scaled by 20 GeV for the embedding, two labeled beam vectors and a time vector. Our detector inputs for [Komiske et al.’s PFN](https://arxiv.org/abs/1810.05165) differ. M2v3 (ours) retains [Petitjean et al.’s joint `SlimRMSNorm` and global token](https://github.com/heidelberg-hepml/lgatr) throughout 12 blocks. Our pair bias uses log pair mass squared, chord distance, a transverse-momentum-like splitting scale, energy sharing and pair energy fraction with numerical offsets. These all-pairs features do not reconstruct a declustering tree. Only the boost and associated rest-frame arithmetic use double precision in the normal FP32 path. [Equations and conditions](docs/architecture.md) · [Bias code](src/collider_ml/models/lund_bias.py) · [Coupling](src/collider_ml/models/coupled_slim.py)

Our [SplitBlockMuon implementation](src/collider_ml/training/optimizers.py) adapts [Jordan et al.’s Muon](https://github.com/KellerJordan/Muon). It separates selected fused matrix projections before a standard Newton–Schulz iteration and uses [Loshchilov & Hutter’s AdamW](https://arxiv.org/abs/1711.05101) on other parameters. Our partitioning choice draws on [Manolache & Niepert’s work on equivariant optimization](https://arxiv.org/abs/2609.08381). Our separate BlockNorm-AdamW variant, detector-frame pair ablation, partial-AUC surrogate and proposed pretrained fusion lack full comparisons. The [method review](reports/standardized-methods-review.md) distinguishes these variants from the cited algorithms.

### Why these checks?

[Breso-Pla et al., Explicit or Implicit?](https://arxiv.org/abs/2603.08802) compare ways to encode physics in networks. To test the value of our explicit additions we need matched comparisons and separate [component checks](reports/reviews/ablations.md). [Bahl et al.’s work on top spin and CP](https://arxiv.org/abs/2611.05463) motivated our [early normalization screen](reports/experiments/t1_stage1_screening/experiment.md) on a different task. [Agarwal et al.](https://arxiv.org/abs/2606.21790) motivate our [readout checks](reports/reviews/probe-sensitivity.md). Predicting a jet property from hidden features shows it is accessible. Whether a classifier relies on that property is a separate question.

[Pang et al.’s SURF](https://arxiv.org/abs/2511.15779) estimates performance limits with a surrogate distribution. Its likelihood ratio supplies a reference for that distribution. It cannot tell us how much room remains for improvement on these simulated jets or in detector data.


## Other Top comparisons on the full test set

Each table compares two fits on the same jets. The [first table](#main-top-result-against-the-widened-prior-baseline) compares M2v3 (ours) with B2 (prior, widened here). The [complete report](reports/reviews/direct-comparisons.md) repeats each comparison after excluding overlaps. A favorable interval describes these fixed weights. It cannot establish a consistent gain across training seeds.

<!-- BEGIN all-comparisons -->
#### M2v3 (ours) against B1 (prior)

| Metric | M2v3 (ours) | B1 (prior) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.295%** | 94.177% | +0.118 pp | [+0.079 pp, +0.160 pp] | M2v3 (ours) |
| AUC ↑ | **0.987298** | 0.986817 | +0.000481 | [+0.000409, +0.000553] | M2v3 (ours) |
| NLL ↓ | **0.142859** | 0.145382 | -0.002523 | [-0.002927, -0.002137] | M2v3 (ours) |
| NLL(T) ↓ | **0.141886** | 0.144473 | -0.002587 | [-0.002941, -0.002238] | M2v3 (ours) |
| R50 ↑ | **573.62** | 537.01 | +36.61 | [-10.47, +81.40]<br>100,000 draws [-8.43, +80.47] | Unresolved<br>Unresolved |
| R30 ↑ | **2347.84** | 2148.02 | +199.82 | [-165.47, +665.65]<br>100,000 draws [-172.83, +672.74] | Unresolved<br>Unresolved |
| Brier ↓ | **0.042175** | 0.042977 | -0.000801 | [-0.000929, -0.000669] | M2v3 (ours) |
| ECE ↓ | 0.007588 | **0.007067** | +0.000521 | [+0.000109, +0.000891] | Descriptive |
| ECE(T) ↓ | 0.001435 | **0.001165** | +0.000269 | [-0.000389, +0.000864] | Descriptive |
| Time ↓ | 6.573 h | **4.426 h** | +2.147 h | — | Descriptive |

#### M2v3 (ours) against C2 (prior, adapted here)

| Metric | M2v3 (ours) | C2 (prior, adapted here) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.295%** | 91.698% | +2.597 pp | [+2.526 pp, +2.672 pp] | M2v3 (ours) |
| AUC ↑ | **0.987298** | 0.971725 | +0.015573 | [+0.015255, +0.015904] | M2v3 (ours) |
| NLL ↓ | **0.142859** | 0.204104 | -0.061244 | [-0.062341, -0.060123] | M2v3 (ours) |
| NLL(T) ↓ | **0.141886** | 0.204073 | -0.062187 | [-0.063213, -0.061135] | M2v3 (ours) |
| R50 ↑ | **573.62** | 94.80 | +478.82 | [+421.60, +543.73] | M2v3 (ours) |
| R30 ↑ | **2347.84** | 302.72 | +2045.12 | [+1640.82, +2671.96] | M2v3 (ours) |
| Brier ↓ | **0.042175** | 0.061356 | -0.019180 | [-0.019527, -0.018816] | M2v3 (ours) |
| ECE ↓ | 0.007588 | **0.001463** | +0.006125 | [+0.005205, +0.006512] | Descriptive |
| ECE(T) ↓ | 0.001435 | **0.001336** | +0.000099 | [-0.000828, +0.000887] | Descriptive |
| Time ↓ | 6.573 h | **0.193 h** | +6.380 h | — | Descriptive |

#### M2v3 (ours) against M2v2 (ours, earlier)

| Metric | M2v3 (ours) | M2v2 (ours, earlier) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.295%** | 94.197% | +0.099 pp | [+0.060 pp, +0.138 pp] | M2v3 (ours) |
| AUC ↑ | **0.987298** | 0.986742 | +0.000556 | [+0.000476, +0.000636] | M2v3 (ours) |
| NLL ↓ | **0.142859** | 0.146988 | -0.004129 | [-0.004612, -0.003664] | M2v3 (ours) |
| NLL(T) ↓ | **0.141886** | 0.145119 | -0.003233 | [-0.003640, -0.002826] | M2v3 (ours) |
| R50 ↑ | **573.62** | 487.71 | +85.90 | [+40.28, +129.32]<br>100,000 draws [+40.72, +131.44] | M2v3 (ours)<br>M2v3 (ours) |
| R30 ↑ | **2347.84** | 1999.15 | +348.69 | [-32.23, +823.72]<br>100,000 draws [-27.62, +824.06] | Unresolved<br>Unresolved |
| Brier ↓ | **0.042175** | 0.042995 | -0.000819 | [-0.000956, -0.000679] | M2v3 (ours) |
| ECE ↓ | **0.007588** | 0.007747 | -0.000159 | [-0.000602, +0.000172] | Descriptive |
| ECE(T) ↓ | **0.001435** | 0.002549 | -0.001114 | [-0.001951, +0.000073] | Descriptive |
| Time ↓ | 6.573 h | **6.115 h** | +0.457 h | — | Descriptive |

#### M2v2 (ours, earlier) against B2 (prior, widened here)

| Metric | M2v2 (ours, earlier) | B2 (prior, widened here) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.197%** | 94.168% | +0.028 pp | [-0.015 pp, +0.071 pp] | Unresolved |
| AUC ↑ | **0.986742** | 0.986720 | +0.000022 | [-0.000064, +0.000104] | Unresolved |
| NLL ↓ | 0.146988 | **0.145948** | +0.001040 | [+0.000526, +0.001552] | B2 (prior, widened here) |
| NLL(T) ↓ | 0.145119 | **0.144969** | +0.000150 | [-0.000291, +0.000589] | Unresolved |
| R50 ↑ | 487.71 | **531.35** | -43.64 | [-86.36, +1.30]<br>100,000 draws [-86.43, +1.39] | Unresolved<br>Unresolved |
| R30 ↑ | 1999.15 | **2294.48** | -295.33 | [-701.59, +56.61]<br>100,000 draws [-700.63, +58.81] | Unresolved<br>Unresolved |
| Brier ↓ | **0.042995** | 0.043110 | -0.000115 | [-0.000270, +0.000042] | Unresolved |
| ECE ↓ | 0.007747 | **0.007426** | +0.000321 | [-0.000052, +0.000791] | Descriptive |
| ECE(T) ↓ | 0.002549 | **0.001386** | +0.001162 | [+0.000118, +0.001985] | Descriptive |
| Time ↓ | 6.115 h | **4.589 h** | +1.527 h | — | Descriptive |

#### M2v2 (ours, earlier) against B1 (prior)

| Metric | M2v2 (ours, earlier) | B1 (prior) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.197%** | 94.177% | +0.020 pp | [-0.021 pp, +0.060 pp] | Unresolved |
| AUC ↑ | 0.986742 | **0.986817** | -0.000075 | [-0.000156, +0.000013] | Unresolved |
| NLL ↓ | 0.146988 | **0.145382** | +0.001606 | [+0.001103, +0.002101] | B1 (prior) |
| NLL(T) ↓ | 0.145119 | **0.144473** | +0.000646 | [+0.000202, +0.001064] | B1 (prior) |
| R50 ↑ | 487.71 | **537.01** | -49.29 | [-94.63, -5.10]<br>100,000 draws [-95.16, -5.51] | B1 (prior)<br>B1 (prior) |
| R30 ↑ | 1999.15 | **2148.02** | -148.87 | [-495.69, +202.46]<br>100,000 draws [-507.05, +206.54] | Unresolved<br>Unresolved |
| Brier ↓ | 0.042995 | **0.042977** | +0.000018 | [-0.000130, +0.000172] | Unresolved |
| ECE ↓ | 0.007747 | **0.007067** | +0.000680 | [+0.000300, +0.001123] | Descriptive |
| ECE(T) ↓ | 0.002549 | **0.001165** | +0.001383 | [+0.000285, +0.002062] | Descriptive |
| Time ↓ | 6.115 h | **4.426 h** | +1.690 h | — | Descriptive |

#### M2v2 (ours, earlier) against C2 (prior, adapted here)

| Metric | M2v2 (ours, earlier) | C2 (prior, adapted here) | Left − right | 95% paired range | Range favors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy ↑ | **94.197%** | 91.698% | +2.499 pp | [+2.430 pp, +2.574 pp] | M2v2 (ours, earlier) |
| AUC ↑ | **0.986742** | 0.971725 | +0.015017 | [+0.014703, +0.015345] | M2v2 (ours, earlier) |
| NLL ↓ | **0.146988** | 0.204104 | -0.057116 | [-0.058285, -0.055989] | M2v2 (ours, earlier) |
| NLL(T) ↓ | **0.145119** | 0.204073 | -0.058954 | [-0.060010, -0.057915] | M2v2 (ours, earlier) |
| R50 ↑ | **487.71** | 94.80 | +392.92 | [+351.37, +448.69] | M2v2 (ours, earlier) |
| R30 ↑ | **1999.15** | 302.72 | +1696.43 | [+1358.42, +2154.62] | M2v2 (ours, earlier) |
| Brier ↓ | **0.042995** | 0.061356 | -0.018361 | [-0.018719, -0.018008] | M2v2 (ours, earlier) |
| ECE ↓ | 0.007747 | **0.001463** | +0.006284 | [+0.005416, +0.006721] | Descriptive |
| ECE(T) ↓ | 0.002549 | **0.001336** | +0.001213 | [+0.000200, +0.001752] | Descriptive |
| Time ↓ | 6.115 h | **0.193 h** | +5.922 h | — | Descriptive |
<!-- END all-comparisons -->

## Published baseline landscape

**Ours first, then the paper value** and its reported spread when available. Every reference comes from other researchers. Accuracy is a fraction. Bold marks the larger central value on each of the four metrics, all of which favor higher values. Training and size describe the published model. Different rounding, inputs, pretraining, splits and evaluation procedures can all affect this comparison. Small differences can fall below the published rounding precision. Use the [same-jet comparisons](#what-changed-on-the-same-jets) to evaluate the local changes.

<!-- BEGIN references -->
| Task | Published method, credit and tables | Our point vs paper | Training and size | Acc. | AUC | R50 | R30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top | `PFN-r.r.` · Komiske et al.<br>[1810.05165 T5](https://arxiv.org/pdf/1810.05165) · [2411.00446 T2](https://arxiv.org/pdf/2411.00446) · [2505.03258 T1](https://arxiv.org/pdf/2505.03258) | M2v3 (ours) higher on all four | scratch<br>86.1K | **0.942950** vs 0.932 | **0.987298** vs 0.9819 | **573.62** vs 247 ± 3 | **2347.84** vs 888 ± 17 |
| Top | `ParticleNet` · Qu & Gouskos<br>[1902.08570 TII](https://arxiv.org/pdf/1902.08570) · [1902.08570 TIV](https://arxiv.org/pdf/1902.08570) | M2v3 (ours) higher on all four | scratch<br>366K | **0.942950** vs 0.94 | **0.987298** vs 0.9858 | **573.62** vs 397 ± 7 | **2347.84** vs 1615 ± 93 |
| Top | `ParT (longer)` · Qu et al., longer run reported by Petitjean et al.<br>[2512.17011 T1](https://arxiv.org/pdf/2512.17011) | M2v3 (ours) higher on all four | scratch<br>2.1M | **0.942950** vs 0.9416 | **0.987298** vs 0.9865 | **573.62** vs 485 ± 15 | **2347.84** vs 1808 ± 33 |
| Top | `MIParT` · Wu et al.<br>[2407.08682 TII](https://arxiv.org/pdf/2407.08682) · [2407.08682 TIV](https://arxiv.org/pdf/2407.08682) | M2v3 (ours) higher on all four | scratch<br>720.9K | **0.942950** vs 0.942 | **0.987298** vs 0.9868 | **573.62** vs 505 ± 8 | **2347.84** vs 2010 ± 97 |
| Top | `IAFormer*` · Esmail et al.<br>[2505.03258 T1](https://arxiv.org/pdf/2505.03258) | M2v3 (ours) higher on all four | scratch<br>211K | **0.942950** vs 0.942 | **0.987298** vs 0.987 | **573.62** vs 510 ± 6 | **2347.84** vs 2012 ± 30 |
| Top | `LLoCa-Transformer*` · Favaro et al.<br>[2508.14898 T8](https://arxiv.org/pdf/2508.14898) · [2512.17011 T1](https://arxiv.org/pdf/2512.17011) | M2v3 (ours) higher on all four | scratch<br>2.0M | **0.942950** vs 0.9416 | **0.987298** vs 0.9866 | **573.62** vs 492 ± 15 | **2347.84** vs 2150 ± 130 |
| Top | `L-GATr*` · Brehmer et al.<br>[2411.00446 T2](https://arxiv.org/pdf/2411.00446) · [2512.17011 T1](https://arxiv.org/pdf/2512.17011) | M2v3 (ours) higher on all four | scratch<br>1.1M | **0.942950** vs 0.9423 | **0.987298** vs 0.987 | **573.62** vs 540 ± 20 | **2347.84** vs 2240 ± 70 |
| Top | `L-GATr-slim*` · Petitjean et al.<br>[2512.17011 T1](https://arxiv.org/pdf/2512.17011) | M2v3 (ours) higher on all four | scratch<br>2.0M | **0.942950** vs 0.942 | **0.987298** vs 0.9869 | **573.62** vs 546 ± 7 | **2347.84** vs 2264 ± 93 |
| Top | `PET v2-s` · Bhimji et al.<br>[2510.24066 TII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) | M2v3 (ours) higher on all four | scratch<br>3M | **0.942950** vs 0.9427 | **0.987298** vs 0.987 | **573.62** vs 505 ± 14 | **2347.84** vs 2167 ± 153 |
| Top | `OmniLearned-s` · Bhimji et al.<br>[2510.24066 TII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) | M2v3 (ours) higher on R50 / lower on Accuracy, AUC, R30 | pretrained<br>3M | 0.942950 vs **0.944** | 0.987298 vs **0.9875** | **573.62** vs 565 ± 12 | 2347.84 vs **2637 ± 128** |
| Top | `L-GATr-slim*-f.t.` · Petitjean et al., fine-tuning reported by Favaro et al.<br>[2608.02735 T4](https://arxiv.org/pdf/2608.02735) | M2v3 (ours) lower on all four | pretrained<br>48M | 0.942950 vs **0.9446** | 0.987298 vs **0.988** | 573.62 vs **693 ± 17** | 2347.84 vs **3062 ± 84** |
| Top | `OmniLearned-m` · Bhimji et al.<br>[2510.24066 TII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) | M2v3 (ours) lower on all four | pretrained<br>58M | 0.942950 vs **0.944** | 0.987298 vs **0.988** | 573.62 vs **656 ± 12** | 2347.84 vs **3208 ± 176** |
| Top | `OmniLearned-l` · Bhimji et al.<br>[2510.24066 TII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) | M2v3 (ours) lower on all four | pretrained<br>423M | 0.942950 vs **0.944** | 0.987298 vs **0.988** | 573.62 vs **688 ± 9** | 2347.84 vs **3486 ± 157** |
| QG | `ParT exp` · Qu et al.<br>[2202.03772 T6](https://arxiv.org/pdf/2202.03772) · [2505.03258 T2](https://arxiv.org/pdf/2505.03258) | M4a (ours) higher on all four | scratch<br>2.14M | **0.843015** vs 0.84 | **0.914528** vs 0.9121 | **41.88** vs 41.3 ± 0.3 | **105.15** vs 101.2 ± 1.1 |
| QG | `PET v2-s` · Bhimji et al.<br>[2510.24066 TIII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) | M4a (ours) higher on all four | scratch<br>3M | **0.843015** vs 0.842 | **0.914528** vs 0.9137 | **41.88** vs 41.7 ± 0.4 | **105.15** vs 104.4 ± 1.3 |
| QG | `IAFormer*` · Esmail et al.<br>[2505.03258 T2](https://arxiv.org/pdf/2505.03258) | M4a (ours) higher on R30 / lower on Accuracy, AUC, R50 | scratch<br>171K | 0.843015 vs **0.844** | 0.914528 vs **0.9172** | 41.88 vs **42 ± 0.3** | **105.15** vs 101 ± 1.1 |
| QG | `OmniLearned-m` · Bhimji et al.<br>[2510.24066 TIII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) | M4a (ours) lower on all four | pretrained<br>58M | 0.843015 vs **0.845** | 0.914528 vs **0.9162** | 41.88 vs **43.2 ± 0.1** | 105.15 vs **111.2 ± 1.5** |
<!-- END references -->

Stars are retained from source model names. Each paper uses its own training, evaluation and uncertainty conventions. The accuracy and size for [Komiske et al.’s PFN](https://arxiv.org/abs/1810.05165) come from comparison tables, and model size is approximate. The [source notes](reports/state-of-the-art-review.md) explain differing parameter counts and input conventions. Published scores supply context only. No local-versus-paper significance test is justified.

## Runs and resources

**Training is paused.** The [quark–gluon follow-up](reports/reviews/qg-comparison.md) is complete. Further training and validation experiments are [postponed](reports/progress.md#stopping-point). No restart is scheduled.

<!-- BEGIN progress -->
**Original study** · **8 test evaluations** (7 Top, 1 QG), **7 released checkpoints**, and **2 paused fits**. C1b (our input control) reuses a model. The observed benchmark training seed is 42. No registered multi-seed test is complete. The original queue is paused.

**Full-length ablations.** The [first A3-Reg trace](results/_partial_top.json) ends at training step 15,000. Its last logged validation was at step 10,000. The separate attempt [`t1_a3_reg_followup_s42`](results/_partial_top_followup.json) ends at training step 3,400 with no logged validation. A1-Reg has a [protocol](reports/reviews/full-ablation-plan.md) but no archived fit. No frozen test result exists for either ablation. The early factorial study is separate.

| Fit | Best | Saved | Last log | Resumes | Hours | GPU alloc. | GPU reserved | CPU % | RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [B1 (prior)](https://huggingface.co/BurnyCoder/collider-ml-t1-b1-top-muon-reg-s42) | 95,000 | 100,000 | 100,000 | — | 4.426 | 1.681 | 3.039 | 17.9 | 26.01 |
| [B2 (prior, widened here)](https://huggingface.co/BurnyCoder/collider-ml-t1-b2-c2-matched-muon-reg-s42) | 100,000 | 100,000 | 100,000 | — | 4.589 | 1.733 | 3.166 | 16.6 | 27.63 |
| [C1a (our label control)](https://huggingface.co/BurnyCoder/collider-ml-t1-c1a-top-shuffled-s42) | 2,000 | 2,000 | 2,000 | — | 0.132 | 2.229 | 4.531 | 14.7 | 19.68 |
| [C2 (prior, adapted here)](https://huggingface.co/BurnyCoder/collider-ml-t1-c2-top-pfn-s42) | 30,000 | 30,000 | 30,000 | — | 0.193 | 0.099 | 0.229 | 61.9 | 19.05 |
| [M2v2 (ours, earlier)](https://huggingface.co/BurnyCoder/collider-ml-t1-m2-c2-top-muon-s42) | 75,000 | 100,000 | 100,400 | 40,000 | 6.115 | 2.246 | 4.559 | 14.6 | 20.90 |
| [M2v3 (ours)](https://huggingface.co/BurnyCoder/collider-ml-t1-m2-c3-top-muon-reg-s42) | 100,000 | 100,000 | 100,000 | 80,000 | 6.573 | 2.314 | 4.621 | 23.1 | 30.85 |
| [M4a (ours)](https://huggingface.co/BurnyCoder/collider-ml-t1-m4a-qg-exp-muon-reg-s42) | 90,000 | 100,000 | 100,000 | — | 5.890 | 2.296 | 4.615 | 42.5 | 27.93 |
| M1 (our prototype) | 50,000 | 50,000 | 50,200 | 2,500, 10,000 | — | 3.484 | 6.982 | 44.7 | 31.14 |
| B5a (prior, paused) | 35,000 | 40,000 | 42,600 | — | — | 1.681 | 3.041 | 50.1 | 27.83 |

[Telemetry](results/_provenance.json) from local runs. Hours are reported elapsed training time, including validation where timed. Dashes indicate no recorded value or no restart. Memory in GiB shows peak PyTorch allocation, maximum sampled GPU reservation and maximum sampled system RAM. CPU is the mean of system samples. These are neither total GPU usage nor dedicated process CPU/RAM. C1b (our input control) reused M2v2 (ours, earlier). M1 (our prototype) and B5a (prior, paused) are paused. No cloud training charge was reported. The original logs lack electricity, energy, GPU utilization and total search cost measurements.

### Follow-up hardware measurements

Through validation at update 25,000 of 100,000 in the fresh QG baseline (prior), median whole-GPU activity was 75% at 1,989 regular samples versus 30% at 126 optimizer logs. The two schedules observe different parts of the workload. Memory is in GiB. The table gives mean GPU activity, CPU and RAM. CPU and RAM cover the model process and the whole host. GPU use includes other processes. The observation span omits startup or shutdown time outside sampling. For the Pythia assessment, direct sampling of the interpreter began partway through validation. The observation window includes bootstrap calculations. [Timing, hardware and validation scores](reports/experiments/resource-use.md)

| Observed windows | Samples | Span (min) | GPU busy | VRAM mean / max | CPU process / host | RAM process / host |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Interrupted QG attempt · prior](results/resources/qg-interrupted.json.gz) | 117 | 3.9 | 75.5% | 3.59 / 3.89 | 30.0% / 61.5% | 4.96 / 26.20 |
| QG training · prior [start](results/resources/qg-start.json.gz) + [rest](results/resources/qg-rest.json.gz) | 7,705 | 257.4 | 77.5% | 4.81 / 5.18 | 32.1% / 48.6% | 3.78 / 24.96 |
| [QG assessment · prior](results/resources/qg-eval.json.gz) | 140 | 4.6 | 38.4% | 2.87 / 3.21 | 20.7% / 34.8% | 3.79 / 25.22 |
| [M4a (ours) transfer · ours](results/resources/qg-m4a.json.gz) | 100 | 3.3 | 36.3% | 3.09 / 4.69 | 16.2% / 28.5% | 1.89 / 23.36 |
| [QG transfer · prior](results/resources/qg-slim.json.gz) | 187 | 6.2 | 32.4% | 2.98 / 3.48 | 16.9% / 30.1% | 1.60 / 22.95 |
| [Early Top validation replay · all released fits](results/resources/top-replay.json.gz) | 369 | 12.3 | 68.8% | 3.17 / 4.65 | 5.7% / 17.4% | 1.87 / 18.35 |
<!-- END progress -->

[Run matrix with configurations](reports/runs.md) · [Progress](reports/progress.md) · [All experiments](reports/experiments/experiments.md) · [Learnings](reports/experiments/learnings.md)

## Explore the evidence

[![Interactive results explorer showing a test jet and conditional intervals for the wider-baseline comparison.](assets/figures/explorer_screenshot.png)](https://burnycoder.github.io/collider-physics-machine-learning/)

Use the [interactive explorer](https://burnycoder.github.io/collider-physics-machine-learning/) to switch between baseline models, compare exclusion policies, inspect the saved jets and follow the recorded training curves. The dashed reference line in a paired comparison means equal scores.

## Reproduction and monitoring

Use Python 3.12, [uv](https://docs.astral.sh/uv/), Git and a TeX installation with `pdflatex` and BibTeX for the paper. The lock targets the CUDA 12.8 PyTorch index. The analysis works on CPU. The full training recipes expect an NVIDIA GPU. [Setup, data locations, version pins and limitations](docs/reproducibility.md) · [Check the publication and scores without running models](docs/reproducibility.md#independent-cpu-checks)

```powershell
git clone https://github.com/BurnyCoder/collider-physics-machine-learning.git
Set-Location collider-physics-machine-learning
uv sync --frozen
uv run --frozen python scripts/regenerate_all.py
```

That one command checks the archived inputs and rebuilds the result tables, scientific figures, reports, model cards, paper and explorer data. Add `--skip-pdf` for a system without TeX. Screenshots are captures. To recompute scores and paired intervals from the frozen arrays or serve the explorer locally, use the relevant command below. No training or dataset download is needed for either.

```powershell
uv run --frozen python scripts/audit_scores.py
uv run --frozen python scripts/regenerate_all.py
uv run --frozen python -m http.server 8080 --bind 127.0.0.1 --directory site
```

For a new local experiment, create `.env` from [the example](.env.example) if needed and edit the storage paths. Use a unique run ID. The [pipeline](src/collider_ml/pipeline.py) prepares data, builds the model, trains with validation checkpoints, then evaluates the selected model and stores scores and examples. The tests include synthetic training. Start the optional monitor in another terminal. It reads local logs and does not run inference.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
uv run --frozen pytest -q
uv run --frozen uvicorn collider_ml.dashboard.server:app --host 127.0.0.1 --port 8765
```

```powershell
uv run --frozen python scripts/train.py --config configs/t1_m2_c3_top_muon_reg.yaml --run-id replication_m2v3_s42
```

The [local monitor](docs/reproducibility.md#reading-the-training-monitor) reads timestamped training and validation logs. Here it shows the final logged **validation** point of [M2v3 (ours)](reports/experiments/t1_m2_c3_top_muon_reg_s42/experiment.md), with illustrative jet displays. These plots describe one training trajectory.

In this archived capture the axes extend slightly past the stated angular limits. The [current monitor](src/collider_ml/dashboard/static/monitor.js) uses the same scale for the axis endpoints and particle positions. The [geometry test](tests/monitor_geometry.cjs) checks both directions.

![Archived monitor reading logs for M2v3 (ours). Training loss, validation ranking, memory counters and validation jets use separate labels.](assets/figures/monitor_screenshot.png)

The original capture below records an earlier interface during M1 (our prototype). Its “live” badge meant polling, and its memory limit was a target. Its jet drawings used unequal axis scales. Use the current monitor for geometry and the [telemetry](results/_provenance.json) for resource measurements.

![Historical live dashboard during M1 (our prototype). The local FastAPI monitor reads logs, losses, validation metrics and jet predictions.](assets/figures/dashboard_screenshot.png)

[Local dashboard](http://127.0.0.1:8765) · [Static interactive results](https://burnycoder.github.io/collider-physics-machine-learning/) · [Dashboard implementation](src/collider_ml/dashboard/)

## Conference poster

![Conference poster with the architecture, comparison against the wider baseline, paired intervals, quark–gluon results and control limitations.](assets/figures/neurips_poster.png)

## Evidence, background and remaining work

- The [independent review](reports/reviews/independent-2026-12-29.md) found no architecture error requiring replacement of the published scores. The [hypothesis assessment](reports/reviews/hypothesis-evidence-2026-12-29.md) explains why they cannot establish which component helped. Before running the proposed B3 baseline, initialize its [edge statistics](docs/architecture.md) on training data and restore them with the weights. The [original wrapper](reports/reviews/physics-methods-2026-12-29.md) could fit those statistics on evaluation inputs. No reported benchmark used B3.
- [Literature review](reports/literature-review.md) · [Published benchmarks](reports/state-of-the-art-review.md) · [Standard methods](reports/standardized-methods-review.md) · [Architecture](docs/architecture.md) · [Datasets](docs/datasets.md)
- [Preregistration](reports/preregistration.md) · [Plan](reports/plan.md) · [Summary](reports/summary.md) · [Independent audit protocol](reports/reviews/independent-protocol.md) · [Review archive](reports/reviews/)
- The original [README](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05/README.md), [design review](reports/reviews/review-01-design.md), [code review](reports/reviews/review-02-code.md) and [wrap-up](reports/reviews/review-07-wrapup.md) are historical records. The independent analysis supersedes their scientific interpretations.

### To do

- [x] Archive the validation screens, local comparisons and two shuffle controls. Recompute the fixed-checkpoint evidence and document split overlap.
- [ ] Resolve the shuffled-label failure and check duplicate groups before fitting any confirmatory models. Predefine new disjoint evaluation data, multiplicity rules and matched training budgets.
- [ ] Run full-length paired training seeds and single-component ablations for our coupling, pair map, numerical floors, normalization, pooling, precision and optimizer variants. Include [Chen et al.’s Lion](https://arxiv.org/abs/2302.06675), [Favaro et al.’s LLoCa](https://arxiv.org/abs/2508.14898), [Qu et al.’s ParT](https://arxiv.org/abs/2202.03772) and our proposed tail-loss comparison.
- [ ] Replicate the [same-width QG comparison](reports/reviews/qg-comparison.md) across training seeds and complete a separately validated JetClass pipeline. Distinguish transfer from retraining.
- [ ] Verify checkpoint preprocessing for [Bhimji et al.’s OmniLearned](https://arxiv.org/abs/2510.24066), then test our proposed coordinate reflections, residual adaptation and fusion against standalone models and standard validation-only logistic stacking. Publish all outcomes, including negative ones.
