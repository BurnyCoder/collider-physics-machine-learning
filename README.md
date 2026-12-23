# Can particle pairs improve jet tagging?

A jet is a spray of particles. A fast top quark can decay into several smaller sprays that a detector reconstructs as one jet. Other processes in quantum chromodynamics (QCD) can look similar. On [simulated Top jets](https://zenodo.org/records/2603256), we asked whether a network could tell them apart more reliably by comparing particle pairs in the jet’s own rest frame and letting two kinds of internal features interact.

We extended [L-GATr-slim](https://arxiv.org/abs/2512.17011) in PyTorch and compared it with a wider version of the original network. **For these fitted models, the extension ranked jets better and gave lower log loss.** The larger [resampling check](reports/reviews/precision.md) favors it over the wider model at one background rejection cut. That result does not extend to the other cut or the original-width model. We have one benchmark training seed, repeated jets across splits, and a shuffled-label check that missed its target. The study cannot establish a general advantage or identify which change improved learning.

We also trained from scratch to separate quark and gluon jets using particle identities. A second research track proposes adapting [OmniLearned](https://arxiv.org/abs/2510.24066). It has no experimental result here.

<!-- BEGIN qg -->
The original slim QG run B5a remains paused. A fresh same-width fit has started. Validation selection and test assessment are pending. External predictions on Herwig are pending. [Design, data and contrasts](reports/reviews/qg-comparison.md)
<!-- END qg -->

[Interactive explorer](https://burnycoder.github.io/collider-physics-machine-learning/) · [Paper](reports/paper.pdf) · [Independent review](reports/reviews/independent-review.md) · [Evidence and corrections](results/README.md) · [Model collection](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb)

![Overview for sharing. A real example from the simulation, the changes to the classifier, paired differences and study limitations.](assets/figures/x_twitter_summary.png)

## What changed on the same jets?

**M2v3** combines the new interactions. **B2** is the closest local comparison by parameter count. **B1** keeps the standard width. All three share the Top inputs, optimizer recipe, regularization settings, update budget and checkpoint criterion. Model size, random number consumption, wall time and development effort differ. **M2v2** is an earlier recipe. It also changed regularization, learning-rate schedule and pair features.

<!-- BEGIN headline -->
Across 404,000 Top test jets, M2v3 scored **94.295%** accuracy and **0.987298** AUC, versus **94.168%** and **0.986720** for B2. M2v3 took 6.57 recorded training hours to B2’s 4.59. The following differences use the same test rows for both models. Brackets give 95% percentile intervals over 2,000 class-stratified paired bootstrap draws. They condition on these checkpoints and temperatures.

| M2v3 minus | Sample | NLL | AUC | R50 | R30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B2 | full | -0.003089 [-0.003481, -0.002686] | +0.000578 [0.000506, 0.000648] | +42.27 [0.00, 84.35] | +53.36 [-335.91, 506.96] |
| B2 | filtered | -0.003050 [-0.003439, -0.002643] | +0.000569 [0.000495, 0.000640] | +41.50 [2.62, 83.75] | +83.38 [-315.84, 556.64] |

**How much does the simulation matter?** With 100,000 paired draws per panel, the M2v3 minus B2 R50 interval is [+3.01, +84.67] on the full sample and [+1.47, +84.06] after filtering. In independent batches of 2,000 draws, the respective lower bounds were positive in 47/50 and 39/50 batches. This measures simulation variability on fixed scores. It cannot resolve uncertainty from the original split, training or adaptive selection. R30 against B2 and both rejection intervals against B1 still span zero. [Endpoint precision](reports/reviews/precision.md)
<!-- END headline -->

![Observed full and filtered test differences with paired intervals and an explicit zero line. Both full-sample rejection intervals in the original resampling calculation touch or cross zero.](assets/figures/paired_intervals.png)

**Reading the scores.** Accuracy counts correct decisions at probability 0.5. ROC AUC measures how often a signal jet ranks above a background jet, giving half credit for ties. Negative log likelihood (NLL) penalizes confident mistakes. NLL(T) uses one temperature fitted to validation scores. R50 and R30 are the reciprocals of the background fractions accepted when retaining 50% and 30% of signal. Small numbers of surviving background jets make these ratios noisy. [Definitions and uncertainty](reports/standardized-methods-review.md) · [Paired results](results/_score_audit.json)

<!-- BEGIN local -->
| Run | Task | Method | Params | Accuracy ↑ | AUC ↑ | NLL ↓ | NLL(T) ↓ | R50 ↑ | R30 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [M2v3](results/t1_m2_c3_top_muon_reg_s42.json) | Top | Coupled GLU + smooth pair bias | 2,327,284 | 94.295% | 0.987298 | 0.142859 | 0.141886 | 573.62 | 2347.84 |
| [B2](results/t1_b2_c2_matched_muon_reg_s42.json) | Top | Wider L-GATr-slim | 2,339,042 | 94.168% | 0.986720 | 0.145948 | 0.144969 | 531.35 | 2294.48 |
| [B1](results/t1_b1_top_muon_reg_s42.json) | Top | L-GATr-slim | 2,030,626 | 94.177% | 0.986817 | 0.145382 | 0.144473 | 537.01 | 2148.02 |
| [M2v2](results/t1_m2_c2_top_muon_s42.json) | Top | Coupled GLU + hard pair floor | 2,327,284 | 94.197% | 0.986742 | 0.146988 | 0.145119 | 487.71 | 1999.15 |
| [C2](results/t1_c2_top_pfn_s42.json) | Top | Local PFN | 57,130 | 91.698% | 0.971725 | 0.204104 | 0.204073 | 94.80 | 302.72 |
| [C1a](results/t1_c1a_top_shuffled_s42.json) | Top | Shuffled training labels | 2,327,284 | 54.350% | 0.574311 | 0.692786 | 0.687486 | 2.48 | 4.54 |
| [C1b](results/t1_c1b_top_featshuffle_s42.json) | Top | Permuted M2v2 inputs | 2,327,284 | 49.889% | 0.498575 | 3.192615 | 2.727663 | 1.99 | 3.32 |
| [M4a](results/t1_m4a_qg_exp_muon_reg_s42.json) | QG | QG with particle ID | 2,327,860 | 84.301% | 0.914528 | 0.370976 | 0.370205 | 41.88 | 105.15 |

**Experiment reports**  [M2v3](reports/experiments/t1_m2_c3_top_muon_reg_s42/experiment.md) · [B2](reports/experiments/t1_b2_c2_matched_muon_reg_s42/experiment.md) · [B1](reports/experiments/t1_b1_top_muon_reg_s42/experiment.md) · [M2v2](reports/experiments/t1_m2_c2_top_muon_s42/experiment.md) · [C2](reports/experiments/t1_c2_top_pfn_s42/experiment.md) · [C1a](reports/experiments/t1_c1a_top_shuffled_s42/experiment.md) · [C1b](reports/experiments/t1_c1b_top_featshuffle_s42/experiment.md) · [M4a](reports/experiments/t1_m4a_qg_exp_muon_reg_s42/experiment.md)
<!-- END local -->

C2 is the local [Particle Flow Network](https://arxiv.org/abs/1810.05165) (PFN) control. The historical architecture nickname `C2` in config filenames instead denotes the combination used in M2v2. C1a shuffled training labels. C1b permuted whole test jets against the original labels using M2v2 weights. M4a uses a [different dataset](https://zenodo.org/records/3164691) and a different positive class. Compare its row only with quark–gluon (QG) results.

### What held up, and what failed

<!-- BEGIN checks -->
- **Repeated jets.** 4,692 validation rows matched training. 4,727 test rows matched training and 1,569 matched validation. Removing either kind of test overlap and keeping one copy per remaining input left 396,909 jets. The AUC and log-loss differences persist. In the original 2,000 draws the R50 interval against B2 touched zero on the full sample and excluded zero after filtering. See the [larger simulation](reports/reviews/precision.md) for uncertainty in these bounds. Filtering cannot undo development on overlapping data. [Source audit](results/_split_audit.json)
- **C1a failed** the registered 0.49–0.51 AUC band with 0.574311 [0.572659, 0.576131]. The training-label permutation had correlation -0.000528 with the original labels. Clean validation-prefix AUC moved from 0.373171 to 0.574382, and the higher value selected the checkpoint. Raw top probabilities spanned 0.49317–0.50905. NLL was 0.692786 versus 0.693147 for a constant half-probability. **C1b passed** with 0.498575 [0.496731, 0.500152]. Neither control can certify absence of leakage. [Controls and calibration](reports/experiments/t1_c1a_top_shuffled_s42/experiment.md)
- **Boosts and probes.** At γ = 5 the archived mean relative logit error under joint boosts was 0.001694 for M2v3 and 0.029415 for M2v2. This exceeds the registered FP32 tolerance. A linear readout of M2v3 features recovered jet mass with R² 0.9785, multiplicity with 0.9442 and approximate τ₃ with 0.8537. Accessibility alone cannot establish what the classifier uses. [Per-run diagnostics](reports/experiments/t1_m2_c3_top_muon_reg_s42/experiment.md)
<!-- END checks -->

- **Early ablations.** The [validation screens](reports/experiments/t1_stage1_screening/experiment.md) disfavored separate normalization and the end-only class-attention replacement. Removing the pair bias gave mixed results across metrics. The short runs influenced the later design. They cannot decide the registered test-set hypotheses.
- **Generalization.** The QG result describes a separate model trained on the local file split of simulated light-flavor jets. The Top model was never applied zero-shot to QG. Different generators, detectors, real data and JetClass remain untested. [Dataset definitions](docs/datasets.md)
- **Selection and uncertainty.** Later recipes followed earlier test reports. The [registered stage-two tests](reports/preregistration.md) require independent fits that were never completed. The [review](reports/reviews/independent-review.md) evaluates each prediction separately, including the control failure and the limits on causal attribution.

<!-- BEGIN supplement -->
Replayed **8 of 8** archived evaluations from pinned parameters. Of 6,049,000 validation and test predictions, 6,049,000 matched both logits exactly and 0 changed the predicted class. Maximum absolute change in class-one probability 0. These counts include the same jets across runs. On M2v3, 0/1,024 jets changed decisions under at least one joint FP32 boost, versus 166/1,024 with fixed lab references. On M4a, 0/1,024 jets changed decisions under at least one joint FP32 boost, versus 198/1,024 with fixed lab references. M2v2 changed class on 3 distinct jets under joint FP32 boosts. The largest absolute probability change under a joint FP32 boost was 0.176 (M2v2). For the same model the FP64 maximum was 7.902e-08. Stable accuracy can hide both probability drift and offsetting class changes. Numerical agreement on a fixed prefix cannot establish exact symmetry. [Release check](reports/reviews/released-weights.md) · [Follow-up protocol](reports/reviews/validation-control-protocol.md)

Validation-only controls have 9 of 9 fits frozen and 9 assessments complete. At training seed 42, 5/5 final AUCs on B fell outside [0.49, 0.51] (range 0.4212 to 0.6489). At permutation seed 1337, 5/5 final AUCs on B fell outside [0.49, 0.51] (range 0.3166 to 0.5810). A selected the earlier state in 6/9 fits. Among these, selection raised B AUC in 6, lowered it in 0 and left it unchanged in 0. Out-of-band ranking recurred with a different shuffled target assignment and the same initialization and input order. The two groups share the first fit. The original C1a failure stands.

On the first optimizer batch, only the shuffled labels matched both logged loss and gradient norm within tolerance in 9/9 fits. Both assignments matched in 0, and the shuffled targets missed at least one tolerance in 0. Replaying the released states on A and B reproduced both logits exactly for 1,728,000 of 1,728,000 predictions with 0 class changes. Jets recur across states. This check cannot certify the targets of every update or the historical fit. [Validation control study](reports/reviews/validation-controls.md)

![AUC at three states on validation jets outside checkpoint selection. Intervals condition on the trained models.](assets/figures/validation_controls.png)

### Why can shuffled training labels still yield a ranking?

On validation panel B, for 9 of 9 final shuffled-training-label controls, reassigning evaluation labels within mass and particle-count bins gave an average AUC closer to the observed AUC than the unrestricted mean of 0.5. Observed minus expected AUC ranged from -0.010088 to +0.023323. Our original label control C1a still scored 0.573954 against a joint-bin mean of 0.544775 on B. The remaining gap has no unique explanation. This post hoc check cannot rule out leakage. [All assignments and checks](reports/reviews/control-ranking.md)

![Observed and expected AUC on validation panel B under restricted label permutations](assets/figures/rank_reference.png)

### Ranking at similar mass and particle count

On filtered Top jets, proximity to the reference top mass alone gives AUC 0.9273. Comparing signal and background within the same 10 GeV mass and five-particle count bins gives 0.9314 for M2v3 and 0.9280 for B2. The paired difference is 0.003389 [0.002743, 0.004036] (approximate conditional 95% interval). The required class support leaves 57,280/198,384 background and 193,283/198,525 signal jets. This post hoc comparison changes the population and leaves finer variation within bins. It cannot isolate a mechanism. [Methods and all strata](reports/reviews/input-sensitivity.md)

![Pooled and within-bin AUC with common support and conditional intervals](assets/figures/conditional_auc.png)

### Which jet properties can a linear model read out?

On 2,000 Top and 2,000 QG test jets, the rank correlations between local and FastJet τ₃/τ₂ were 0.8796 and 0.5751. These observables are sensitive to the definition. Fixed-penalty and control readouts are available for 6 of 6 taggers.

After excluding repeated jets and matches to earlier splits, a ridge regression on M2v3 features gave test R² 0.9785 for mass (9,839 jets). For τ₃/τ₂ (1,987 jets), R² was 0.5897 using local axes and 0.6152 using exclusive kₜ axes in FastJet. For this last target, permuting validation targets gave -0.0347 and predicting their mean gave -0.0007. Negative R² means greater squared error than predicting the test mean. The two definitions have different target variances. Recovering a property from features cannot establish that it drives classification.

For mass the original shuffled M2v3 regression scored 0.0245. Of 2,000 new response permutations, 601 gave positive test R² and 88 reached or exceeded that first shuffled value. This conditional reference describes the effect of reassigning validation targets. It cannot establish that the classification experiment is free of leakage. [Targets and controls](reports/reviews/probe-sensitivity.md)

![Test R² with conditional intervals for mass and two definitions of the substructure ratio, including permuted targets and mean predictions](assets/figures/probe_controls.png)

### What happens if an added component is switched off?

Validation-only interventions cover 4 of 4 eligible classifiers. M2v3 used 397,494 retained validation jets. Turning off each addition separately changed raw log loss by Pair +0.684683, S→V +0.000666, V→S +0.861490 nats per jet. Positive changes mean worse predictions. Removing all three changed 203,780 class decisions. At the same zero logit-difference cut the edited network predicted class one on 0 of 397,494 jets, with AUC 0.900184. Pair is the additive attention bias. S→V and V→S are the extra scalar-to-vector and vector-to-scalar projections. These changes test reliance by fitted networks. Training with the component absent could give different results. [All edits and checks](reports/reviews/ablations.md)

![Changes in raw validation loss after removing or halving a contribution. Each panel has its own marked scale.](assets/figures/ablation.png)

### Quark and gluon jets across simulations

The original slim QG run B5a remains paused. A fresh same-width fit has started. Validation selection and test assessment are pending. External predictions on Herwig are pending. [Design, data and contrasts](reports/reviews/qg-comparison.md)

![Constituent counts for quark and gluon jets from each simulation](assets/figures/qg_counts.png)
<!-- END supplement -->

### Curves, uncertainty and physical diagnostics

![Logged validation cross-entropy on Top and validation AUC on QG. The paused QG baseline stops at its last validation.](assets/figures/training_curves.png)

The earlier run’s validation loss rose late in training. That pattern is consistent with overfitting. It cannot establish memorization or assign the change to weight decay. The [log extract](results/_provenance.json) includes restarts and the [interactive explorer](https://burnycoder.github.io/collider-physics-machine-learning/) also shows individual training-loss samples. Training is supervised with cross-entropy. There is no reinforcement-learning reward curve.

![Top rejection, with one-seed jet bootstrap intervals for local fits and separate markers for values and spreads reported in papers.](assets/figures/leaderboard_comparison.png)

![Quark–gluon rejection on a different task. Published points use their own inputs, splits and training recipes.](assets/figures/qg_exp_comparison.png)

<!-- BEGIN diagnostics -->
| Run | Brier | T | ECE | ECE(T) | dCor ± SE | JSD | Window R50 | Window R30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2v3 | 0.04218 | 1.12683 | 0.00759 | 0.00143 | 0.6644 ± 0.0025 | 0.6397 | 108.52 | 474.54 |
| B2 | 0.04311 | 1.12464 | 0.00743 | 0.00139 | 0.6757 ± 0.0026 | 0.6498 | 104.86 | 399.97 |
| B1 | 0.04298 | 1.12028 | 0.00707 | 0.00117 | 0.6723 ± 0.0025 | 0.6424 | 106.05 | 417.88 |
| M2v2 | 0.04299 | 1.17931 | 0.00775 | 0.00255 | 0.6692 ± 0.0026 | 0.6383 | 95.56 | 399.97 |
| C2 | 0.06136 | 1.02902 | 0.00146 | 0.00134 | 0.7975 ± 0.0018 | 0.6529 | 17.79 | 54.26 |
| C1a | 0.24982 | 0.03259 | 0.04218 | 0.00484 | 0.0757 ± 0.0025 | 0.0016 | 2.56 | 4.87 |
| C1b | 0.46417 | 1.17931 | 0.45064 | 0.44092 | — | — | — | — |
| M4a | 0.11469 | 1.07839 | 0.01199 | 0.00310 | 0.2052 ± 0.0035 | 0.3088 | 30.22 | 89.47 |
<!-- END diagnostics -->

Brier score is the mean squared error of the signal probability. Expected calibration error (ECE) compares confidence to accuracy in bins. Lower is better for both. The background distance correlation (dCor) and Jensen–Shannon divergence (JSD) measure different forms of dependence on jet mass. A high rejection score can coexist with substantial mass distortion. SE denotes the block jackknife standard error. Window columns recompute the rejection inside a restricted mass range. C1b mixes input classes by design, so its physical diagnostics are omitted here. [Code](src/collider_ml/evaluation/diagnostics.py) · [Corrected C1b alignment](reports/experiments/t1_c1b_top_featshuffle_s42/experiment.md)

## What the models see

![Eight simulated Top jets. Each panel gives the truth label, mass, transverse momentum, multiplicity and top probabilities from the main model, two baselines and a shuffle control.](assets/figures/sample_jets_comparison.png)

Each dot shows a constituent relative to its jet in pseudorapidity (an angular coordinate along the beam) and azimuth (angle around the beam). Larger dots carry more transverse momentum, the momentum perpendicular to the beam. The display stores up to the first 40 particles, while N counts all retained particles. These are the lowest-index jets in each class, chosen for illustration. Numbers are raw probabilities of **top**, rounded for display. A printed zero can represent a small positive value. [Example extraction](src/collider_ml/training/trainer.py)

<!-- BEGIN examples -->
| Test row | Truth | N | pT (GeV) | Mass (GeV) | M2v3 | B2 | B1 | M2v2 | C2 | C1a |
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

C1b sees different inputs. Its [examples](results/t1_c1b_top_featshuffle_s42.json) retain the original target labels for the negative control. The [explorer](https://burnycoder.github.io/collider-physics-machine-learning/) shows all runs, including the separately trained QG model.

## How it works

### Intuition

A particle’s energy and direction depend on the observer. The mass reconstructed from the combined four-momentum does not change under a Lorentz transformation. With a well-defined jet rest frame, pairs can be compared there without choosing an arbitrary viewing direction. The network gets pairwise measurements and can learn which ones to emphasize. Both the usefulness of the measurements and the numerical stability of the computation have to be checked. [Lorentz geometry](docs/architecture.md) · [Lund-plane motivation](https://arxiv.org/abs/1807.04758)

### For machine-learning readers

The [backbone](https://github.com/heidelberg-hepml/lgatr) carries four-vectors and scalar features. A gated linear unit (GLU) lets a learned function regulate another feature. The new block lets scalars regulate the vector gate and returns invariant vector products to the scalar output. A small network maps particle-pair observables to attention biases. The new output weights start at zero. This preserves the initial function under [matched weights and settings](tests/test_scientific_contract.py). Training can change the new paths. Bias features follow the pairwise-attention idea of [Particle Transformer](https://arxiv.org/abs/2202.03772), with a different frame and feature map.

![Detailed data flow for embedding, pair bias, joint attention, coupled feed-forward layers, training and evaluation. The pretrained track is deferred.](assets/figures/architecture_diagram.png)

```mermaid
flowchart TD
    D["Simulated jets and labels"] --> T["Top four-momenta and reference tokens"]
    D --> Q["QG four-momenta, ID and charge"]
    T --> S["Local L-GATr-slim baselines B1 and B2"]
    T --> P["PFN with detector features"]
    T --> A["M2v3 and earlier M2v2"]
    Q --> G["M4a from scratch and paused B5a"]
    subgraph E["Extended model"]
        J["Retained particles"] --> R["Jet rest frame and pair observables"]
        R --> B["Shared pair network and per-head bias"]
        J --> N["Joint normalization and attention"]
        B --> N
        N --> C["Vector and scalar gates"]
        C --> O["Global scalar readout"]
    end
    A --> J
    G -->|M4a| J
    S --> V["Validation selection and temperature"]
    P --> V
    O --> V
    V --> F["Full test scores and overlap sensitivity"]
    F --> U["Paired intervals, mass, probe and boost diagnostics"]
    U --> W["Paper, figures, model cards and explorer"]
    D -.-> H["Proposed Track 2 · OmniLearned, reflections and fusion"]
```

### For collider and equivariance researchers

Top uses the $(+,-,-,-)$ metric, particle four-momenta scaled by 20 GeV for the embedding, two labeled beam vectors and a time vector. Detector-frame PFN features are distinct from the Top transformer inputs. M2v3 retains joint `SlimRMSNorm` and a global token throughout 12 blocks. Its pair bias uses log pair mass squared, chord distance, a transverse-momentum-like splitting scale, energy sharing and pair energy fraction with numerical offsets. These all-pairs features do not reconstruct a declustering tree. Only the boost and associated rest-frame arithmetic use double precision in the normal FP32 path. [Equations and conditions](docs/architecture.md) · [Bias code](src/collider_ml/models/lund_bias.py) · [Coupling](src/collider_ml/models/coupled_slim.py)

The local [SplitBlockMuon implementation](src/collider_ml/training/optimizers.py) separates selected fused matrix projections before a Newton–Schulz update and uses AdamW on other parameters. Matrix partitioning is a design choice motivated by [equivariant optimization](https://arxiv.org/abs/2609.08381). The separate BlockNorm-AdamW alternative, detector-frame pair ablation, partial-AUC surrogate and pretrained fusion lack full comparisons. The [method review](reports/standardized-methods-review.md) distinguishes these variants from the cited algorithms.

### Why these checks?

[Explicit or Implicit?](https://arxiv.org/abs/2603.08802) compares ways to encode physics in networks. To test the value of our explicit additions we need matched comparisons and separate [component checks](reports/reviews/ablations.md). [Work on top spin and CP](https://arxiv.org/abs/2611.05463) motivated the [early normalization screen](reports/experiments/t1_stage1_screening/experiment.md) on a different task. [Agarwal et al.](https://arxiv.org/abs/2606.21790) motivate our [readout checks](reports/reviews/probe-sensitivity.md). Predicting a jet property from hidden features shows it is accessible. Whether a classifier relies on that property is a separate question.

[SURF](https://arxiv.org/abs/2511.15779) estimates performance limits with a surrogate distribution. Its likelihood ratio supplies a reference for that distribution. It cannot tell us how much room remains for improvement on these simulated jets or in detector data.


## Published baseline landscape

<!-- BEGIN references -->
| Task | Published method | Training | Size | Acc. | AUC | R50 | R30 | Tables |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top | `PFN-r.r.` | scratch | 86.1K | 0.932 | 0.9819 | 247 ± 3 | 888 ± 17 | [1810.05165 T5](https://arxiv.org/pdf/1810.05165) · [2411.00446 T2](https://arxiv.org/pdf/2411.00446) · [2505.03258 T1](https://arxiv.org/pdf/2505.03258) |
| Top | `ParticleNet` | scratch | 366K | 0.94 | 0.9858 | 397 ± 7 | 1615 ± 93 | [1902.08570 TII](https://arxiv.org/pdf/1902.08570) · [1902.08570 TIV](https://arxiv.org/pdf/1902.08570) |
| Top | `ParT (longer)` | scratch | 2.1M | 0.9416 | 0.9865 | 485 ± 15 | 1808 ± 33 | [2512.17011 T1](https://arxiv.org/pdf/2512.17011) |
| Top | `MIParT` | scratch | 720.9K | 0.942 | 0.9868 | 505 ± 8 | 2010 ± 97 | [2407.08682 TII](https://arxiv.org/pdf/2407.08682) · [2407.08682 TIV](https://arxiv.org/pdf/2407.08682) |
| Top | `IAFormer*` | scratch | 211K | 0.942 | 0.987 | 510 ± 6 | 2012 ± 30 | [2505.03258 T1](https://arxiv.org/pdf/2505.03258) |
| Top | `LLoCa-Transformer*` | scratch | 2.0M | 0.9416 | 0.9866 | 492 ± 15 | 2150 ± 130 | [2508.14898 T8](https://arxiv.org/pdf/2508.14898) · [2512.17011 T1](https://arxiv.org/pdf/2512.17011) |
| Top | `L-GATr*` | scratch | 1.1M | 0.9423 | 0.987 | 540 ± 20 | 2240 ± 70 | [2411.00446 T2](https://arxiv.org/pdf/2411.00446) · [2512.17011 T1](https://arxiv.org/pdf/2512.17011) |
| Top | `L-GATr-slim*` | scratch | 2.0M | 0.942 | 0.9869 | 546 ± 7 | 2264 ± 93 | [2512.17011 T1](https://arxiv.org/pdf/2512.17011) |
| Top | `PET v2-s` | scratch | 3M | 0.9427 | 0.987 | 505 ± 14 | 2167 ± 153 | [2510.24066 TII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) |
| Top | `OmniLearned-s` | pretrained | 3M | 0.944 | 0.9875 | 565 ± 12 | 2637 ± 128 | [2510.24066 TII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) |
| Top | `L-GATr-slim*-f.t.` | pretrained | 48M | 0.9446 | 0.988 | 693 ± 17 | 3062 ± 84 | [2608.02735 T4](https://arxiv.org/pdf/2608.02735) |
| Top | `OmniLearned-m` | pretrained | 58M | 0.944 | 0.988 | 656 ± 12 | 3208 ± 176 | [2510.24066 TII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) |
| Top | `OmniLearned-l` | pretrained | 423M | 0.944 | 0.988 | 688 ± 9 | 3486 ± 157 | [2510.24066 TII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) |
| QG | `ParT exp` | scratch | 2.14M | 0.84 | 0.9121 | 41.3 ± 0.3 | 101.2 ± 1.1 | [2202.03772 T6](https://arxiv.org/pdf/2202.03772) · [2505.03258 T2](https://arxiv.org/pdf/2505.03258) |
| QG | `PET v2-s` | scratch | 3M | 0.842 | 0.9137 | 41.7 ± 0.4 | 104.4 ± 1.3 | [2510.24066 TIII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) |
| QG | `IAFormer*` | scratch | 171K | 0.844 | 0.9172 | 42 ± 0.3 | 101 ± 1.1 | [2505.03258 T2](https://arxiv.org/pdf/2505.03258) |
| QG | `OmniLearned-m` | pretrained | 58M | 0.845 | 0.9162 | 43.2 ± 0.1 | 111.2 ± 1.5 | [2510.24066 TIII](https://arxiv.org/pdf/2510.24066) · [2510.24066 TV](https://arxiv.org/pdf/2510.24066) |
<!-- END references -->

Stars are retained from source model names. Each paper uses its own training, evaluation and uncertainty conventions. The PFN accuracy and size come from comparison tables, and model size is approximate. The [source notes](reports/state-of-the-art-review.md) explain differing parameter counts and input conventions. Published scores supply context only. No local-versus-paper significance test is justified.

## Runs and resources

<!-- BEGIN progress -->
**Original study** · **8 test evaluations** (7 Top, 1 QG), **7 released checkpoints**, and **2 paused fits**. C1b reuses a model. The observed benchmark training seed is 42. No registered multi-seed test is complete. The original queue is paused.

| Fit | Best | Saved | Last log | Resumes | Hours | GPU alloc. | GPU reserved | CPU % | RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [B1](https://huggingface.co/BurnyCoder/collider-ml-t1-b1-top-muon-reg-s42) | 95,000 | 100,000 | 100,000 | — | 4.426 | 1.681 | 3.039 | 17.9 | 26.01 |
| [B2](https://huggingface.co/BurnyCoder/collider-ml-t1-b2-c2-matched-muon-reg-s42) | 100,000 | 100,000 | 100,000 | — | 4.589 | 1.733 | 3.166 | 16.6 | 27.63 |
| [C1a](https://huggingface.co/BurnyCoder/collider-ml-t1-c1a-top-shuffled-s42) | 2,000 | 2,000 | 2,000 | — | 0.132 | 2.229 | 4.531 | 14.7 | 19.68 |
| [C2](https://huggingface.co/BurnyCoder/collider-ml-t1-c2-top-pfn-s42) | 30,000 | 30,000 | 30,000 | — | 0.193 | 0.099 | 0.229 | 61.9 | 19.05 |
| [M2v2](https://huggingface.co/BurnyCoder/collider-ml-t1-m2-c2-top-muon-s42) | 75,000 | 100,000 | 100,400 | 40,000 | 6.115 | 2.246 | 4.559 | 14.6 | 20.90 |
| [M2v3](https://huggingface.co/BurnyCoder/collider-ml-t1-m2-c3-top-muon-reg-s42) | 100,000 | 100,000 | 100,000 | 80,000 | 6.573 | 2.314 | 4.621 | 23.1 | 30.85 |
| [M4a](https://huggingface.co/BurnyCoder/collider-ml-t1-m4a-qg-exp-muon-reg-s42) | 90,000 | 100,000 | 100,000 | — | 5.890 | 2.296 | 4.615 | 42.5 | 27.93 |
| M1 | 50,000 | 50,000 | 50,200 | 2,500, 10,000 | — | 3.484 | 6.982 | 44.7 | 31.14 |
| B5a | 35,000 | 40,000 | 42,600 | — | — | 1.681 | 3.041 | 50.1 | 27.83 |

[Telemetry](results/_provenance.json) from local runs. Hours are reported elapsed training time, including validation where timed. Dashes indicate no recorded value or no restart. Memory in GiB shows peak PyTorch allocation, maximum sampled GPU reservation and maximum sampled system RAM. CPU is the mean of system samples. These are neither total GPU usage nor dedicated process CPU/RAM. C1b reused M2v2. M1 and B5a are paused. No cloud training charge was reported. Electricity, energy, GPU utilization and total search cost were not measured.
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

The [local monitor](docs/reproducibility.md#reading-the-training-monitor) reads timestamped training and validation logs. Here it shows the final logged **validation** point of [M2v3](reports/experiments/t1_m2_c3_top_muon_reg_s42/experiment.md), with illustrative jet displays. These plots describe one training trajectory.

![Current monitor reading archived M2v3 logs. Training loss, validation ranking, memory counters and validation jets use separate labels.](assets/figures/monitor_screenshot.png)

The original capture below records an earlier interface. Its “live” badge meant polling, and its memory limit was a target. Its jet drawings used unequal axis scales. Use the current monitor for geometry and the [telemetry](results/_provenance.json) for resource measurements.

![Historical live dashboard during M1. The local FastAPI monitor reads logs, losses, validation metrics and jet predictions.](assets/figures/dashboard_screenshot.png)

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
- [ ] Run paired training seeds and single-component ablations for the coupling, pair map, numerical floors, normalization, pooling, precision and optimizer. Include Lion, LLoCa, ParT and the tail-loss comparison.
- [ ] Replicate the [same-width QG comparison](reports/reviews/qg-comparison.md) across training seeds and complete a separately validated JetClass pipeline. Distinguish transfer from retraining.
- [ ] Verify checkpoint preprocessing for OmniLearned, then test coordinate reflections, residual adaptation and fusion against standalone models and validation-only logistic stacking. Publish all outcomes, including negative ones.
