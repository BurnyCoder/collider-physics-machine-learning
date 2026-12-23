# Can particle pairs improve jet tagging?

A jet is a spray of particles. A fast top quark can decay into several smaller sprays that a detector reconstructs as one jet. Other processes in quantum chromodynamics (QCD) can look similar. On [simulated Top jets](https://zenodo.org/records/2603256), we asked whether a network could tell them apart more reliably by comparing particle pairs in the jet’s own rest frame and letting two kinds of internal features interact.

**What we added.** [Petitjean et al. developed L-GATr-slim](https://arxiv.org/abs/2512.17011), the neural network we started from. Our contribution is [a specific combination of two changes](docs/architecture.md). Each particle pair can change how much attention the particles pay to one another, using measurements in the jet’s rest frame. The network can also pass information both ways between features with a direction and features without one. Our main Top model is **M2v3 (ours)**. We implemented and trained it in PyTorch.

**Where ours did better.** M2v3 (ours) made more correct decisions, ranked signal jets higher relative to background, and gave lower log loss than both of our local fits of [Petitjean et al.’s L-GATr-slim](https://arxiv.org/abs/2512.17011). The larger [resampling check](reports/reviews/precision.md) favors our extension over the widened baseline when keeping half the signal jets (R50). The stricter cut (R30) and both rejection comparisons with the original-width baseline remain uncertain.

**Where ours did worse.** Both local fits of the prior Top transformer took less [recorded training time](results/_provenance.json) and had slightly lower [binned calibration error](#curves-uncertainty-and-physical-diagnostics), before and after adjusting confidence. M2v2 (ours, earlier) also lost to both on log loss and background rejection. These are [measured tradeoffs](results/_score_audit.json) for one benchmark training seed. Repeated inputs across splits, a failed shuffled-label control and use of earlier test results during development limit generalization. Which change helped learning remains open.

**A different task.** We trained M4a (ours) from scratch to separate [quark and gluon jets](https://zenodo.org/records/3164691) using particle identities. Our proposed second track would adapt [Bhimji et al.’s OmniLearned](https://arxiv.org/abs/2510.24066). That proposal has no measured outcome here.

<!-- BEGIN qg -->
We left B5a (prior, paused) unchanged and started a fresh same-width L-GATr-slim (prior) fit on QG. Validation selection and test assessment are pending. External predictions on Herwig are pending. [Design, data and contrasts](reports/reviews/qg-comparison.md)
<!-- END qg -->

[Interactive explorer](https://burnycoder.github.io/collider-physics-machine-learning/) · [Paper](reports/paper.pdf) · [Independent review](reports/reviews/independent-review.md) · [Evidence and corrections](results/README.md) · [Model collection](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb)

![Our extension and the widened prior baseline on simulated Top jets. A real example from the simulation, paired differences and study limitations.](assets/figures/x_twitter_summary.png)

## What changed on the same jets?

**Who did what.** “Ours” identifies our proposed extensions. “Prior” identifies an architecture developed by other researchers. We trained the local baselines here, so their weights and training settings differ from those in the [published comparisons](#published-baseline-landscape). Our controls deliberately disturb the data. They test the evaluation procedure.

* **M2v3 (ours)** combines the [new gates](src/collider_ml/models/coupled_slim.py) and [smooth pair bias](src/collider_ml/models/lund_bias.py). **M2v2 (ours, earlier)** used a hard floor for pair quantities, a different schedule and different regularization. **M4a (ours)** adapts the later design to the quark–gluon task (QG).
* **B1 (prior)** uses [Petitjean et al.’s L-GATr-slim](https://github.com/heidelberg-hepml/lgatr) at its original width. **B2 (prior, widened here)** changes the [scalar width](configs/t1_b2_c2_matched_muon_reg.yaml) to come close to our parameter count. Both share the Top inputs, optimizer recipe, regularization settings, update budget and checkpoint criterion with M2v3 (ours). Model size, random number consumption, wall time and development effort differ.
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
<!-- END verdict -->

These are observed directions at full precision. A small difference may be indistinguishable from sampling variation. The [paired intervals](reports/summary.md) cover selected performance measures at fixed weights. Timing and calibration comparisons are descriptive. [Definitions](reports/standardized-methods-review.md) · [Test scores](results/_score_audit.json) · [Training time](results/_provenance.json)

### How certain is the main Top comparison?

<!-- BEGIN headline -->
Across 404,000 Top test jets, M2v3 (ours) scored **94.295%** accuracy and **0.987298** AUC, versus **94.168%** and **0.986720** for B2 (prior, widened here). M2v3 (ours) took 6.57 recorded training hours compared with 4.59 for B2 (prior, widened here). The following differences use the same test rows for both models. Brackets give 95% percentile intervals over 2,000 class-stratified paired bootstrap draws. They condition on these checkpoints and temperatures.

| M2v3 (ours) minus | Sample | NLL | AUC | R50 | R30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B2 (prior, widened here) | full | -0.003089 [-0.003481, -0.002686] | +0.000578 [+0.000506, +0.000648] | +42.27 [+0.00, +84.35] | +53.36 [-335.91, +506.96] |
| B2 (prior, widened here) | filtered | -0.003050 [-0.003439, -0.002643] | +0.000569 [+0.000495, +0.000640] | +41.50 [+2.62, +83.75] | +83.38 [-315.84, +556.64] |

**How much does the simulation matter?** With 100,000 paired draws per panel, the M2v3 (ours) minus B2 (prior, widened here) R50 interval is [+3.01, +84.67] on the full sample and [+1.47, +84.06] after filtering. In independent batches of 2,000 draws, the respective lower bounds were positive in 47/50 and 39/50 batches. This measures simulation variability on fixed scores. It cannot resolve uncertainty from the original split, training or adaptive selection. R30 against B2 (prior, widened here) and both rejection intervals against B1 (prior) still span zero. [Endpoint precision](reports/reviews/precision.md)
<!-- END headline -->

![Observed full and filtered test differences with paired intervals and an explicit zero line. Both full-sample rejection intervals in the original resampling calculation touch or cross zero.](assets/figures/paired_intervals.png)

**Reading the scores.** Accuracy counts correct decisions at probability 0.5. ROC AUC measures how often a signal jet ranks above a background jet, giving half credit for ties. Negative log likelihood (NLL) penalizes confident mistakes. NLL(T) uses one temperature fitted to validation scores. R50 and R30 are the reciprocals of the background fractions accepted when retaining 50% and 30% of signal. Small numbers of surviving background jets make these ratios noisy. [Definitions and uncertainty](reports/standardized-methods-review.md) · [Paired results](results/_score_audit.json)

<!-- BEGIN local -->
| Run | Task | Method | Params | Accuracy ↑ | AUC ↑ | NLL ↓ | NLL(T) ↓ | R50 ↑ | R30 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [M2v3 (ours)](results/t1_m2_c3_top_muon_reg_s42.json) | Top | Our coupled gates + smooth rest-frame pair bias | 2,327,284 | 94.295% | 0.987298 | 0.142859 | 0.141886 | 573.62 | 2347.84 |
| [B2 (prior, widened here)](results/t1_b2_c2_matched_muon_reg_s42.json) | Top | Petitjean et al. · L-GATr-slim with our width change | 2,339,042 | 94.168% | 0.986720 | 0.145948 | 0.144969 | 531.35 | 2294.48 |
| [B1 (prior)](results/t1_b1_top_muon_reg_s42.json) | Top | Petitjean et al. · L-GATr-slim, original width | 2,030,626 | 94.177% | 0.986817 | 0.145382 | 0.144473 | 537.01 | 2148.02 |
| [M2v2 (ours, earlier)](results/t1_m2_c2_top_muon_s42.json) | Top | Our earlier coupled gates + hard pair floor | 2,327,284 | 94.197% | 0.986742 | 0.146988 | 0.145119 | 487.71 | 1999.15 |
| [C2 (prior, adapted here)](results/t1_c2_top_pfn_s42.json) | Top | Komiske et al. · PFN with our detector inputs | 57,130 | 91.698% | 0.971725 | 0.204104 | 0.204073 | 94.80 | 302.72 |
| [C1a (our label control)](results/t1_c1a_top_shuffled_s42.json) | Top | Our shuffled training labels | 2,327,284 | 54.350% | 0.574311 | 0.692786 | 0.687486 | 2.48 | 4.54 |
| [C1b (our input control)](results/t1_c1b_top_featshuffle_s42.json) | Top | Our permutation of M2v2 (ours, earlier) inputs | 2,327,284 | 49.889% | 0.498575 | 3.192615 | 2.727663 | 1.99 | 3.32 |
| [M4a (ours)](results/t1_m4a_qg_exp_muon_reg_s42.json) | QG | Our coupled gates + smooth pair bias, with particle ID | 2,327,860 | 84.301% | 0.914528 | 0.370976 | 0.370205 | 41.88 | 105.15 |

**Experiment reports**  [M2v3 (ours)](reports/experiments/t1_m2_c3_top_muon_reg_s42/experiment.md) · [B2 (prior, widened here)](reports/experiments/t1_b2_c2_matched_muon_reg_s42/experiment.md) · [B1 (prior)](reports/experiments/t1_b1_top_muon_reg_s42/experiment.md) · [M2v2 (ours, earlier)](reports/experiments/t1_m2_c2_top_muon_s42/experiment.md) · [C2 (prior, adapted here)](reports/experiments/t1_c2_top_pfn_s42/experiment.md) · [C1a (our label control)](reports/experiments/t1_c1a_top_shuffled_s42/experiment.md) · [C1b (our input control)](reports/experiments/t1_c1b_top_featshuffle_s42/experiment.md) · [M4a (ours)](reports/experiments/t1_m4a_qg_exp_muon_reg_s42/experiment.md)
<!-- END local -->

C1a (our label control) shuffled training labels. C1b (our input control) permuted whole test jets against the original labels using M2v2 (ours, earlier) weights. The positive class for M4a (ours) is a light quark. Compare its row only with other QG scores. The table above preserves the original study. Follow-up scores appear [separately](#quark-and-gluon-jets-across-simulations).

### What held up, and what failed

<!-- BEGIN checks -->
- **Repeated jets.** 4,692 validation rows matched training. 4,727 test rows matched training and 1,569 matched validation. Removing either kind of test overlap and keeping one copy per remaining input left 396,909 jets. The AUC and log-loss differences persist. In the original 2,000 draws the R50 interval against B2 (prior, widened here) touched zero on the full sample and excluded zero after filtering. See the [larger simulation](reports/reviews/precision.md) for uncertainty in these bounds. Filtering cannot undo development on overlapping data. [Source audit](results/_split_audit.json)
- **C1a (our label control) failed** the registered 0.49–0.51 AUC band with 0.574311 [0.572659, 0.576131]. The training-label permutation had correlation -0.000528 with the original labels. Clean validation-prefix AUC moved from 0.373171 to 0.574382, and the higher value selected the checkpoint. Raw top probabilities spanned 0.49317–0.50905. NLL was 0.692786 versus 0.693147 for a constant half-probability. **C1b (our input control) passed** with 0.498575 [0.496731, 0.500152]. Neither control can certify absence of leakage. [Controls and calibration](reports/experiments/t1_c1a_top_shuffled_s42/experiment.md)
- **Boosts and probes.** At γ = 5 the archived mean relative logit error under joint boosts was 0.001694 for M2v3 (ours) and 0.029415 for M2v2 (ours, earlier). This exceeds the registered FP32 tolerance. A linear readout of M2v3 (ours) features recovered jet mass with R² 0.9785, multiplicity with 0.9442 and approximate τ₃ with 0.8537. Accessibility alone cannot establish what the classifier uses. [Per-run diagnostics](reports/experiments/t1_m2_c3_top_muon_reg_s42/experiment.md)
<!-- END checks -->

- **Early ablations.** Our [validation screens](reports/experiments/t1_stage1_screening/experiment.md) disfavored our separate normalization variant and our end-only adaptation of [class attention from Touvron et al.](https://arxiv.org/abs/2103.17239). Removing our pair bias gave mixed results across metrics. The short runs influenced the later design. They cannot decide the registered test-set hypotheses.
- **Generalization.** M4a (ours) trained on the local file split of simulated light-flavor jets. We did not apply our Top model directly to QG. The [simulation follow-up](reports/reviews/qg-comparison.md) is separate. Transfer to other detectors, real data and model performance on JetClass remain untested. [Dataset definitions](docs/datasets.md)
- **Selection and uncertainty.** Later recipes followed earlier test reports. The [registered stage-two tests](reports/preregistration.md) require independent fits that were never completed. The [review](reports/reviews/independent-review.md) evaluates each prediction separately, including the control failure and the limits on causal attribution.

<!-- BEGIN supplement -->
Replayed **8 of 8** archived evaluations from pinned parameters. Of 6,049,000 validation and test predictions, 6,049,000 matched both logits exactly and 0 changed the predicted class. Maximum absolute change in class-one probability 0. These counts include the same jets across runs. On M2v3 (ours), 0/1,024 jets changed decisions under at least one joint FP32 boost, versus 166/1,024 with fixed lab references. On M4a (ours), 0/1,024 jets changed decisions under at least one joint FP32 boost, versus 198/1,024 with fixed lab references. M2v2 (ours, earlier) changed class on 3 distinct jets under joint FP32 boosts. The largest absolute probability change under a joint FP32 boost was 0.176 (M2v2 (ours, earlier)). For the same model the FP64 maximum was 7.902e-08. Stable accuracy can hide both probability drift and offsetting class changes. Numerical agreement on a fixed prefix cannot establish exact symmetry. [Release check](reports/reviews/released-weights.md) · [Follow-up protocol](reports/reviews/validation-control-protocol.md)

Validation-only controls have 9 of 9 fits frozen and 9 assessments complete. At training seed 42, 5/5 final AUCs on B fell outside [0.49, 0.51] (range 0.4212 to 0.6489). At permutation seed 1337, 5/5 final AUCs on B fell outside [0.49, 0.51] (range 0.3166 to 0.5810). A selected the earlier state in 6/9 fits. Among these, selection raised B AUC in 6, lowered it in 0 and left it unchanged in 0. Out-of-band ranking recurred with a different shuffled target assignment and the same initialization and input order. The two groups share the first fit. The original C1a (our label control) failure stands.

On the first optimizer batch, only the shuffled labels matched both logged loss and gradient norm within tolerance in 9/9 fits. Both assignments matched in 0, and the shuffled targets missed at least one tolerance in 0. Replaying the released states on A and B reproduced both logits exactly for 1,728,000 of 1,728,000 predictions with 0 class changes. Jets recur across states. This check cannot certify the targets of every update or the historical fit. [Validation control study](reports/reviews/validation-controls.md)

![AUC at three states on validation jets outside checkpoint selection. Intervals condition on the trained models.](assets/figures/validation_controls.png)

### Why can shuffled training labels still yield a ranking?

On validation panel B, for 9 of 9 final shuffled-training-label controls, reassigning evaluation labels within mass and particle-count bins gave an average AUC closer to the observed AUC than the unrestricted mean of 0.5. Observed minus expected AUC ranged from -0.010088 to +0.023323. Our original label control C1a (our label control) still scored 0.573954 against a joint-bin mean of 0.544775 on B. The remaining gap has no unique explanation. This post hoc check cannot rule out leakage. [All assignments and checks](reports/reviews/control-ranking.md)

![Observed and expected AUC on validation panel B under restricted label permutations](assets/figures/rank_reference.png)

### Ranking at similar mass and particle count

On filtered Top jets, proximity to the reference top mass alone gives AUC 0.9273. Comparing signal and background within the same 10 GeV mass and five-particle count bins gives 0.9314 for M2v3 (ours) and 0.9280 for B2 (prior, widened here). The paired difference is 0.003389 [0.002743, 0.004036] (approximate conditional 95% interval). The required class support leaves 57,280/198,384 background and 193,283/198,525 signal jets. This post hoc comparison changes the population and leaves finer variation within bins. It cannot isolate a mechanism. [Methods and all strata](reports/reviews/input-sensitivity.md)

![Pooled and within-bin AUC with common support and conditional intervals](assets/figures/conditional_auc.png)

### Which jet properties can a linear model read out?

On 2,000 Top and 2,000 QG test jets, the rank correlations between local and [FastJet (Cacciari et al.)](https://arxiv.org/abs/1111.6097) versions of [Thaler & Van Tilburg’s τ₃/τ₂](https://arxiv.org/abs/1011.2268) were 0.8796 and 0.5751. These observables are sensitive to the definition. Fixed-penalty and control readouts are available for 6 of 6 taggers.

After excluding repeated jets and matches to earlier splits, a standard [ridge regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) on M2v3 (ours) features gave test R² 0.9785 for mass (9,839 jets). For τ₃/τ₂ (1,987 jets), R² was 0.5897 using local axes and 0.6152 using exclusive kₜ axes from [Cacciari et al.’s FastJet](https://arxiv.org/abs/1111.6097). For this last target, permuting validation targets gave -0.0347 and predicting their mean gave -0.0007. Negative R² means greater squared error than predicting the test mean. The two definitions have different target variances. Recovering a property from features cannot establish that it drives classification.

For mass the original shuffled M2v3 (ours) regression scored 0.0245. Of 2,000 new response permutations, 601 gave positive test R² and 88 reached or exceeded that first shuffled value. This conditional reference describes the effect of reassigning validation targets. It cannot establish that the classification experiment is free of leakage. [Targets and controls](reports/reviews/probe-sensitivity.md)

![Test R² with conditional intervals for mass and two definitions of the substructure ratio, including permuted targets and mean predictions](assets/figures/probe_controls.png)

### What happens if an added component is switched off?

Validation-only interventions cover 4 of 4 eligible classifiers. M2v3 (ours) used 397,494 retained validation jets. Turning off each addition separately changed raw log loss by Pair +0.684683, S→V +0.000666, V→S +0.861490 nats per jet. Positive changes mean worse predictions. Removing all three changed 203,780 class decisions. At the same zero logit-difference cut the edited network predicted class one on 0 of 397,494 jets, with AUC 0.900184. Pair is the additive attention bias. S→V and V→S are the extra scalar-to-vector and vector-to-scalar projections. These changes test reliance by fitted networks. Training with the component absent could give different results. [All edits and checks](reports/reviews/ablations.md)

![Changes in raw validation loss after removing or halving a contribution. Each panel has its own marked scale.](assets/figures/ablation.png)

### Quark and gluon jets across simulations

We compare M4a (ours) with a new fit of Petitjean et al.’s L-GATr-slim (prior) on Pythia. Both use the same particle identity inputs. Herwig tests the frozen weights, temperatures and validation thresholds on a different simulation. [QG comparison, inputs and assumptions](reports/reviews/qg-comparison.md)

![Constituent counts for quark and gluon jets from each simulation](assets/figures/qg_counts.png)
<!-- END supplement -->

### Curves, uncertainty and physical diagnostics

![Our extensions and local fits of the prior architecture. Logged validation cross-entropy on Top and validation AUC on QG. The paused QG baseline stops at its last validation.](assets/figures/training_curves.png)

Validation loss for M2v2 (ours, earlier) rose late in training. That pattern is consistent with overfitting. It cannot establish memorization or assign the change to weight decay. The [log extract](results/_provenance.json) includes restarts and the [interactive explorer](https://burnycoder.github.io/collider-physics-machine-learning/) also shows individual training-loss samples. We used standard supervised [cross-entropy](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html). There is no reinforcement-learning reward curve.

![Top rejection, with one-seed jet bootstrap intervals for local fits and separate markers for values and spreads reported in papers.](assets/figures/leaderboard_comparison.png)

![Quark–gluon rejection on a different task. Published points use their own inputs, splits and training recipes.](assets/figures/qg_exp_comparison.png)

<!-- BEGIN diagnostics -->
| Run | Brier | T | ECE | ECE(T) | dCor ± SE | JSD | Window R50 | Window R30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2v3 (ours) | 0.04218 | 1.12683 | 0.00759 | 0.00143 | 0.6644 ± 0.0025 | 0.6397 | 108.52 | 474.54 |
| B2 (prior, widened here) | 0.04311 | 1.12464 | 0.00743 | 0.00139 | 0.6757 ± 0.0026 | 0.6498 | 104.86 | 399.97 |
| B1 (prior) | 0.04298 | 1.12028 | 0.00707 | 0.00117 | 0.6723 ± 0.0025 | 0.6424 | 106.05 | 417.88 |
| M2v2 (ours, earlier) | 0.04299 | 1.17931 | 0.00775 | 0.00255 | 0.6692 ± 0.0026 | 0.6383 | 95.56 | 399.97 |
| C2 (prior, adapted here) | 0.06136 | 1.02902 | 0.00146 | 0.00134 | 0.7975 ± 0.0018 | 0.6529 | 17.79 | 54.26 |
| C1a (our label control) | 0.24982 | 0.03259 | 0.04218 | 0.00484 | 0.0757 ± 0.0025 | 0.0016 | 2.56 | 4.87 |
| C1b (our input control) | 0.46417 | 1.17931 | 0.45064 | 0.44092 | — | — | — | — |
| M4a (ours) | 0.11469 | 1.07839 | 0.01199 | 0.00310 | 0.2052 ± 0.0035 | 0.3088 | 30.22 | 89.47 |
<!-- END diagnostics -->

The standard Brier score is the mean squared error of the signal probability. We use [Guo et al.’s calibration approach](https://proceedings.mlr.press/v70/guo17a.html). Expected calibration error (ECE) compares confidence to accuracy in bins. Lower is better for both. The background distance correlation (dCor) and Jensen–Shannon divergence (JSD) measure different forms of dependence on jet mass. A high rejection score can coexist with substantial mass distortion. SE denotes the block jackknife standard error. Window columns recompute rejection inside a restricted mass range. C1b (our input control) mixes input classes by design, so its physical diagnostics are omitted here. [Definitions](reports/standardized-methods-review.md) · [Code](src/collider_ml/evaluation/diagnostics.py) · [Corrected C1b (our input control) alignment](reports/experiments/t1_c1b_top_featshuffle_s42/experiment.md)

## What the models see

![Eight simulated Top jets. Each panel gives the truth label, mass, transverse momentum, multiplicity and top probabilities from our model, two local fits of prior methods and our label control.](assets/figures/sample_jets_comparison.png)

Each dot shows a constituent relative to its jet in pseudorapidity (an angular coordinate along the beam) and azimuth (angle around the beam). Larger dots carry more transverse momentum, the momentum perpendicular to the beam. The display stores up to the first 40 particles, while N counts all retained particles. These are the lowest-index jets in each class, chosen for illustration. Numbers are raw probabilities of **top**, rounded for display. A printed zero can represent a small positive value. [Example extraction](src/collider_ml/training/trainer.py)

<!-- BEGIN examples -->
| Test row | Truth | N | pT (GeV) | Mass (GeV) | M2v3 (ours) | B2 (prior, widened here) | B1 (prior) | M2v2 (ours, earlier) | C2 (prior, adapted here) | C1a (our label control) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | 17 | 604.31 | 73.59 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0002 | 0.5022 |
| 30 | Top | 38 | 551.76 | 165.97 | 0.9998 | 0.9999 | 0.9999 | 1.0000 | 0.9906 | 0.5049 |
| 1 | QCD | 61 | 564.02 | 113.15 | 0.0083 | 0.0095 | 0.0068 | 0.0068 | 0.0093 | 0.5014 |
| 31 | Top | 45 | 636.02 | 179.94 | 0.9986 | 0.9977 | 0.9987 | 0.9997 | 0.9856 | 0.5010 |
| 2 | QCD | 45 | 646.01 | 71.6 | 0.0001 | 0.0002 | 0.0002 | 0.0002 | 0.0000 | 0.5000 |
| 32 | Top | 51 | 646.02 | 175.64 | 0.9993 | 0.9981 | 0.9988 | 0.9996 | 0.9973 | 0.5003 |
| 3 | QCD | 74 | 577.56 | 150.7 | 0.3429 | 0.2961 | 0.3215 | 0.2931 | 0.3335 | 0.5007 |
| 33 | Top | 41 | 566.76 | 170.22 | 0.9813 | 0.9865 | 0.9829 | 0.9996 | 0.9975 | 0.5023 |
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


## Published baseline landscape

**Every reference row comes from other researchers.** The comparison column uses our matching task and the four published central values as printed. Higher is better on these four metrics. It gives the numerical direction only. Different rounding, inputs, pretraining, splits and evaluation procedures can all affect this comparison. Small differences can fall below the published rounding precision. Use the [same-jet comparisons](#what-changed-on-the-same-jets) above to evaluate the local changes.

<!-- BEGIN references -->
| Task | Published method & credit | Our point vs paper | Training | Size | Acc. | AUC | R50 | R30 | Tables |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top | `PFN-r.r.` · Komiske et al. | M2v3 (ours) higher on all four | scratch | 86.1K | 0.932 | 0.9819 | 247 ± 3 | 888 ± 17 | [1810.05165 T5](https://arxiv.org/pdf/1810.05165) · [2411.00446 T2](https://arxiv.org/pdf/2411.00446) · [2505.03258 T1](https://arxiv.org/pdf/2505.03258) |
| Top | `ParticleNet` · Qu & Gouskos | M2v3 (ours) higher on all four | scratch | 366K | 0.94 | 0.9858 | 397 ± 7 | 1615 ± 93 | [1902.08570 TII](https://arxiv.org/pdf/1902.08570) · [1902.08570 TIV](https://arxiv.org/pdf/1902.08570) |
| Top | `ParT (longer)` · Qu et al., longer run reported by Petitjean et al. | M2v3 (ours) higher on all four | scratch | 2.1M | 0.9416 | 0.9865 | 485 ± 15 | 1808 ± 33 | [2512.17011 T1](https://arxiv.org/pdf/2512.17011) |
| Top | `MIParT` · Wu et al. | M2v3 (ours) higher on all four | scratch | 720.9K | 0.942 | 0.9868 | 505 ± 8 | 2010 ± 97 | [2407.08682 TII](https://arxiv.org/pdf/2407.08682) · [2407.08682 TIV](https://arxiv.org/pdf/2407.08682) |
| Top | `IAFormer*` · Esmail et al. | M2v3 (ours) higher on all four | scratch | 211K | 0.942 | 0.987 | 510 ± 6 | 2012 ± 30 | [2505.03258 T1](https://arxiv.org/pdf/2505.03258) |
| Top | `LLoCa-Transformer*` · Favaro et al. | M2v3 (ours) higher on all four | scratch | 2.0M | 0.9416 | 0.9866 | 492 ± 15 | 2150 ± 130 | [2508.14898 T8](https://arxiv.org/pdf/2508.14898) · [2512.17011 T1](https://arxiv.org/pdf/2512.17011) |
| Top | `L-GATr*` · Brehmer et al. | M2v3 (ours) higher on all four | scratch | 1.1M | 0.9423 | 0.987 | 540 ± 20 | 2240 ± 70 | [2411.00446 T2](https://arxiv.org/pdf/2411.00446) · [2512.17011 T1](https://arxiv.org/pdf/2512.17011) |
| Top | `L-GATr-slim*` · Petitjean et al. | M2v3 (ours) higher on all four | scratch | 2.0M | 0.942 | 0.9869 | 546 ± 7 | 2264 ± 93 | [2512.17011 T1](https://arxiv.org/pdf/2512.17011) |
| Top | `PET v2-s` · Bhimji et al. | M2v3 (ours) higher on all four | scratch | 3M | 0.9427 | 0.987 | 505 ± 14 | 2167 ± 153 | [2510.24066 TII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) |
| Top | `OmniLearned-s` · Bhimji et al. | M2v3 (ours) higher on R50 / lower on Accuracy, AUC, R30 | pretrained | 3M | 0.944 | 0.9875 | 565 ± 12 | 2637 ± 128 | [2510.24066 TII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) |
| Top | `L-GATr-slim*-f.t.` · Petitjean et al., fine-tuning reported by Favaro et al. | M2v3 (ours) lower on all four | pretrained | 48M | 0.9446 | 0.988 | 693 ± 17 | 3062 ± 84 | [2608.02735 T4](https://arxiv.org/pdf/2608.02735) |
| Top | `OmniLearned-m` · Bhimji et al. | M2v3 (ours) lower on all four | pretrained | 58M | 0.944 | 0.988 | 656 ± 12 | 3208 ± 176 | [2510.24066 TII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) |
| Top | `OmniLearned-l` · Bhimji et al. | M2v3 (ours) lower on all four | pretrained | 423M | 0.944 | 0.988 | 688 ± 9 | 3486 ± 157 | [2510.24066 TII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) |
| QG | `ParT exp` · Qu et al. | M4a (ours) higher on all four | scratch | 2.14M | 0.84 | 0.9121 | 41.3 ± 0.3 | 101.2 ± 1.1 | [2202.03772 T6](https://arxiv.org/pdf/2202.03772) · [2505.03258 T2](https://arxiv.org/pdf/2505.03258) |
| QG | `PET v2-s` · Bhimji et al. | M4a (ours) higher on all four | scratch | 3M | 0.842 | 0.9137 | 41.7 ± 0.4 | 104.4 ± 1.3 | [2510.24066 TIII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) |
| QG | `IAFormer*` · Esmail et al. | M4a (ours) higher on R30 / lower on Accuracy, AUC, R50 | scratch | 171K | 0.844 | 0.9172 | 42 ± 0.3 | 101 ± 1.1 | [2505.03258 T2](https://arxiv.org/pdf/2505.03258) |
| QG | `OmniLearned-m` · Bhimji et al. | M4a (ours) lower on all four | pretrained | 58M | 0.845 | 0.9162 | 43.2 ± 0.1 | 111.2 ± 1.5 | [2510.24066 TIII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) |
<!-- END references -->

Stars are retained from source model names. Each paper uses its own training, evaluation and uncertainty conventions. The accuracy and size for [Komiske et al.’s PFN](https://arxiv.org/abs/1810.05165) come from comparison tables, and model size is approximate. The [source notes](reports/state-of-the-art-review.md) explain differing parameter counts and input conventions. Published scores supply context only. No local-versus-paper significance test is justified.

## Runs and resources

<!-- BEGIN progress -->
**Original study** · **8 test evaluations** (7 Top, 1 QG), **7 released checkpoints**, and **2 paused fits**. C1b (our input control) reuses a model. The observed benchmark training seed is 42. No registered multi-seed test is complete. The original queue is paused.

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

[Telemetry](results/_provenance.json) from local runs. Hours are reported elapsed training time, including validation where timed. Dashes indicate no recorded value or no restart. Memory in GiB shows peak PyTorch allocation, maximum sampled GPU reservation and maximum sampled system RAM. CPU is the mean of system samples. These are neither total GPU usage nor dedicated process CPU/RAM. C1b (our input control) reused M2v2 (ours, earlier). M1 (our prototype) and B5a (prior, paused) are paused. No cloud training charge was reported. Electricity, energy, GPU utilization and total search cost were not measured.
<!-- END progress -->

[Run matrix with configurations](reports/runs.md) · [Progress](reports/progress.md) · [All experiments](reports/experiments/experiments.md) · [Learnings](reports/experiments/learnings.md)

## Explore the evidence

[![Interactive results explorer showing a test jet and conditional intervals for the wider-baseline comparison.](assets/figures/explorer_screenshot.png)](https://burnycoder.github.io/collider-physics-machine-learning/)

Use the [interactive explorer](https://burnycoder.github.io/collider-physics-machine-learning/) to switch between baseline models, compare exclusion policies, inspect the saved jets and follow the recorded training curves. The dashed reference line in a paired comparison means equal scores.

## Reproduction and monitoring

Use Python 3.12, [uv](https://docs.astral.sh/uv/), Git and a TeX installation with `pdflatex` for the paper. The lock targets the CUDA 12.8 PyTorch index. The analysis works on CPU. The full training recipes expect an NVIDIA GPU. [Setup, data locations, version pins and limitations](docs/reproducibility.md)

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

![Current monitor reading archived logs for M2v3 (ours). Training loss, validation ranking, memory counters and validation jets use separate labels.](assets/figures/monitor_screenshot.png)

The original capture below records an earlier interface during M1 (our prototype). Its “live” badge meant polling, and its memory limit was a target. Its jet drawings used unequal axis scales. Use the current monitor for geometry and the [telemetry](results/_provenance.json) for resource measurements.

![Historical live dashboard during M1 (our prototype). The local FastAPI monitor reads logs, losses, validation metrics and jet predictions.](assets/figures/dashboard_screenshot.png)

[Local dashboard](http://127.0.0.1:8765) · [Static interactive results](https://burnycoder.github.io/collider-physics-machine-learning/) · [Dashboard implementation](src/collider_ml/dashboard/)

## Conference poster

![Conference poster with the architecture, comparison against the wider baseline, paired intervals, quark–gluon results and control limitations.](assets/figures/neurips_poster.png)

## Evidence, background and remaining work

- [Literature review](reports/literature-review.md) · [Published benchmarks](reports/state-of-the-art-review.md) · [Standard methods](reports/standardized-methods-review.md) · [Architecture](docs/architecture.md) · [Datasets](docs/datasets.md)
- [Preregistration](reports/preregistration.md) · [Plan](reports/plan.md) · [Summary](reports/summary.md) · [Independent audit protocol](reports/reviews/independent-protocol.md) · [Review archive](reports/reviews/)
- The original [README](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05/README.md), [design review](reports/reviews/review-01-design.md), [code review](reports/reviews/review-02-code.md) and [wrap-up](reports/reviews/review-07-wrapup.md) are historical records. The independent analysis supersedes their scientific interpretations.

### To do

- [x] Archive the validation screens, local comparisons and two shuffle controls. Recompute the fixed-checkpoint evidence and document split overlap.
- [ ] Resolve the shuffled-label failure and check duplicate groups before fitting any confirmatory models. Predefine new disjoint evaluation data, multiplicity rules and matched training budgets.
- [ ] Run full-length paired training seeds and single-component ablations for our coupling, pair map, numerical floors, normalization, pooling, precision and optimizer variants. Include [Chen et al.’s Lion](https://arxiv.org/abs/2302.06675), [Favaro et al.’s LLoCa](https://arxiv.org/abs/2508.14898), [Qu et al.’s ParT](https://arxiv.org/abs/2202.03772) and our proposed tail-loss comparison.
- [ ] Replicate the [same-width QG comparison](reports/reviews/qg-comparison.md) across training seeds and complete a separately validated JetClass pipeline. Distinguish transfer from retraining.
- [ ] Verify checkpoint preprocessing for [Bhimji et al.’s OmniLearned](https://arxiv.org/abs/2510.24066), then test our proposed coordinate reflections, residual adaptation and fusion against standalone models and standard validation-only logistic stacking. Publish all outcomes, including negative ones.
