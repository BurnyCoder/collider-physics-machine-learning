# Can shuffled training labels leave nonrandom rankings?

[Frozen follow-up protocol](validation-control-protocol.md) · [Original review](independent-review.md) · [Ordered inputs and scores](../../results/controls/README.md) · [Code](../../scripts/validation_control.py) · [Reproduction](../../docs/reproducibility.md#reproduce-the-shuffled-training-label-diagnostic)

**Motivation.** C1a failed its prespecified test AUC band at 0.574311. The direction of that result was known before this follow-up. Permuting training labels leaves the relationship between evaluation features and their true labels intact. Even an untrained scoring rule can produce above- or below-chance rankings. A uniform permutation of evaluation labels at fixed scores has mean AUC one half. [Derivation](../../paper/main.tex) · [Original record](../experiments/t1_c1a_top_shuffled_s42/experiment.md)

## Findings

Validation-only controls have 9 of 9 fits frozen and 9 assessments complete. At training seed 42, 5/5 final AUCs on B fell outside [0.49, 0.51] (range 0.4212 to 0.6489). At permutation seed 1337, 5/5 final AUCs on B fell outside [0.49, 0.51] (range 0.3166 to 0.5810). A selected the earlier state in 6/9 fits. Among these, selection raised B AUC in 6, lowered it in 0 and left it unchanged in 0. Out-of-band ranking recurred with a different shuffled target assignment and the same initialization and input order. The two groups share the first fit. The original C1a failure stands.

Of 9 fixed endpoints, 5 fell below the AUC band and 4 above it. Relative to predicting one half, log loss changed by -0.000280 to +0.000324 nats per jet. Log-odds SD ranged from 0.000282 to 0.002528. Excluding overlaps and repeats from A switched 0/9 checkpoint decisions. Ranks measure ordering even for almost constant probabilities. Neither an AUC difference nor a rank correlation establishes a causal mechanism or proves leakage absent.

The [restricted label permutations](control-ranking.md) ask how much of the pooled ranking persists on average when the class frequencies in mass and multiplicity bins are preserved.

The validation-only shuffled-label matrix is complete. No more runs are scheduled for that control.

## Fixed design

Panel A contains the first 32,000 original validation jets. Its filtered sensitivity keeps 31,615. Panel B consists of the next 32,000 eligible jets through original zero-based index 64,418. A rounded four-momentum match with training or any earlier validation row disqualifies a jet from B. Underlying events could still be shared. This is a new analysis of an existing development split.

Follow the [C1a recipe](../../configs/t1_c1a_top.yaml) on simulated [Top jets](https://zenodo.org/records/2603256). Use the coupled global-token network and smooth pair bias. No dropout. Preserve the split Muon rate 0.0005, auxiliary AdamW rate 0.0003 and respective decay coefficients 0.01 and 0.01. Use 4 microbatches of 32 per update, clip the gradient norm at 1, warm up for 200 updates, then decay by cosine. The only objective is binary classification by two-logit cross-entropy against the full permutation of training labels. Preserve repetitions in training. Each setting follows the earlier recipe to isolate the assignment, initialization and sampling interventions. No hyperparameters are tuned in this follow-up.

Evaluate the initialization but disallow its selection. The higher AUC on A at 1,000 or 2,000 updates selects the checkpoint, with an earlier tie break. Retain all states before computing B. **Primary outcome** is the latter fixed step on B, regardless of the choice on A. No temperature is fitted. The constant 0.5 predictor has AUC 0.5, log loss ln 2 and Brier loss 0.25 by definition.

| Cell | Training seed | Permutation seed | Status | A choice | Fit s | Assessment s | Final B AUC [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1](../experiments/validation_c1a_s42_p1337/experiment.md) | 42 | 1337 | Assessed | 2000 | 534.0 | 76.8 | 0.432102 [0.425744, 0.438387] |
| [2](../experiments/validation_c1a_s42_p1338/experiment.md) | 42 | 1338 | Assessed | 2000 | 531.8 | 76.7 | 0.648589 [0.643193, 0.654495] |
| [3](../experiments/validation_c1a_s42_p1339/experiment.md) | 42 | 1339 | Assessed | 2000 | 526.7 | 85.4 | 0.648858 [0.642870, 0.654951] |
| [4](../experiments/validation_c1a_s42_p1340/experiment.md) | 42 | 1340 | Assessed | 1000 | 525.9 | 85.6 | 0.612589 [0.606109, 0.619088] |
| [5](../experiments/validation_c1a_s42_p1341/experiment.md) | 42 | 1341 | Assessed | 1000 | 544.5 | 90.1 | 0.421187 [0.414973, 0.427285] |
| [6](../experiments/validation_c1a_s0_p1337/experiment.md) | 0 | 1337 | Assessed | 1000 | 519.4 | 76.5 | 0.353346 [0.347300, 0.359528] |
| [7](../experiments/validation_c1a_s1_p1337/experiment.md) | 1 | 1337 | Assessed | 1000 | 515.0 | 76.8 | 0.581017 [0.574480, 0.587124] |
| [8](../experiments/validation_c1a_s2_p1337/experiment.md) | 2 | 1337 | Assessed | 1000 | 515.1 | 76.9 | 0.316607 [0.310785, 0.322543] |
| [9](../experiments/validation_c1a_s3_p1337/experiment.md) | 3 | 1337 | Assessed | 1000 | 513.3 | 77.1 | 0.407009 [0.400872, 0.412908] |

## Did the labels change as intended?

Each training batch is checked against an independently indexed permutation before transfer to the optimizer. The trainable model sees only the four-vectors, type indicators and masks. The [tensor buffer copy](../../src/collider_ml/training/cuda_graphs.py) supplies targets to the cross-entropy calculation separately. Coincidental agreement is expected for binary targets. The original targets are used for these diagnostics, never as the loss target array. The repeated training seed requires identical initial tensors and an identical sequence of consumed rows.

| Cell | Rows | Count | Original top | Assigned top | Agreement | Pearson r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | full | 1,211,000 | 605,477 | 605,477 | 0.499736 | -0.000528 |
| 1 | consumed | 256,000 | 128,078 | 128,401 | 0.499676 | -0.000650 |
| 2 | full | 1,211,000 | 605,477 | 605,477 | 0.499635 | -0.000730 |
| 2 | consumed | 256,000 | 128,078 | 127,907 | 0.500652 | +0.001305 |
| 3 | full | 1,211,000 | 605,477 | 605,477 | 0.499908 | -0.000185 |
| 3 | consumed | 256,000 | 128,078 | 128,436 | 0.500047 | +0.000092 |
| 4 | full | 1,211,000 | 605,477 | 605,477 | 0.500322 | +0.000644 |
| 4 | consumed | 256,000 | 128,078 | 128,198 | 0.500180 | +0.000358 |
| 5 | full | 1,211,000 | 605,477 | 605,477 | 0.499557 | -0.000885 |
| 5 | consumed | 256,000 | 128,078 | 128,153 | 0.499355 | -0.001290 |
| 6 | full | 1,211,000 | 605,477 | 605,477 | 0.499736 | -0.000528 |
| 6 | consumed | 256,000 | 128,033 | 127,765 | 0.499750 | -0.000500 |
| 7 | full | 1,211,000 | 605,477 | 605,477 | 0.499736 | -0.000528 |
| 7 | consumed | 256,000 | 128,278 | 128,108 | 0.500031 | +0.000061 |
| 8 | full | 1,211,000 | 605,477 | 605,477 | 0.499736 | -0.000528 |
| 8 | consumed | 256,000 | 128,138 | 128,081 | 0.499715 | -0.000571 |
| 9 | full | 1,211,000 | 605,477 | 605,477 | 0.499736 | -0.000528 |
| 9 | consumed | 256,000 | 128,012 | 127,634 | 0.500742 | +0.001485 |

## Did validation selection matter?

| Cell | A at 0 | A at 1000 | A at 2000 | Chosen | Filtered choice | Selected B | B selected − final [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.363631 | 0.264519 | 0.426375 | 2000 | 2000 | 0.432102 | +0.000000 [+0.000000, +0.000000] |
| 2 | 0.363631 | 0.648553 | 0.649247 | 2000 | 2000 | 0.648589 | +0.000000 [+0.000000, +0.000000] |
| 3 | 0.363631 | 0.453092 | 0.644141 | 2000 | 2000 | 0.648858 | +0.000000 [+0.000000, +0.000000] |
| 4 | 0.363631 | 0.739995 | 0.609582 | 1000 | 1000 | 0.737048 | +0.124459 [+0.118464, +0.130546] |
| 5 | 0.363631 | 0.698979 | 0.424863 | 1000 | 1000 | 0.697942 | +0.276755 [+0.266412, +0.287303] |
| 6 | 0.302830 | 0.602347 | 0.356830 | 1000 | 1000 | 0.600950 | +0.247603 [+0.236719, +0.258210] |
| 7 | 0.678035 | 0.584614 | 0.573185 | 1000 | 1000 | 0.590770 | +0.009753 [+0.008219, +0.011272] |
| 8 | 0.704411 | 0.612332 | 0.318532 | 1000 | 1000 | 0.607960 | +0.291353 [+0.282676, +0.300751] |
| 9 | 0.339312 | 0.672145 | 0.414921 | 1000 | 1000 | 0.671877 | +0.264868 [+0.254259, +0.275445] |

Filtered choice reapplies the same decision to retained A rows. The selected-minus-final interval holds the original A decision fixed and resamples B jointly. Reusing the final state gives exactly zero difference by construction.

## Comparison to earlier observations

The historical initialization screen reports 1,024 validation jets with unknown row IDs. The new comparison uses the first 1,024. Old values are a [historical transcription](../../results/_screening.json). Compare at the displayed precision. Exact historical batching and the SD convention are unverified. Here SD uses the population denominator and log odds are the two logits’ difference.

| Cell | Seed | Old AUC | Old SD | New AUC | New SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 42 | 0.34853 | 0.01798 | 0.34854 | 0.01798 |
| 2 | 42 | 0.34853 | 0.01798 | 0.34854 | 0.01798 |
| 3 | 42 | 0.34853 | 0.01798 | 0.34854 | 0.01798 |
| 4 | 42 | 0.34853 | 0.01798 | 0.34854 | 0.01798 |
| 5 | 42 | 0.34853 | 0.01798 | 0.34854 | 0.01798 |
| 6 | 0 | 0.28191 | 0.00987 | 0.28191 | 0.00987 |
| 7 | 1 | 0.69442 | 0.01500 | 0.69443 | 0.01500 |
| 8 | 2 | 0.72352 | 0.00491 | 0.72351 | 0.00491 |
| 9 | 3 | 0.32627 | 0.01335 | 0.32627 | 0.01335 |

For the shared cell, original and repeated panel A AUCs compare at step 1,000 from 0.373171 to 0.264519 and step 2,000 from 0.574382 to 0.426375. The rerun uses the corrected training source. No original row trace or untrained state is available to identify a cause of any difference.

## All assessment outcomes

![Conditional B intervals, initialization and fixed follow-up endpoints](../../assets/figures/validation_controls.png)

Intervals use 2,000 stratified paired percentile resamples of B jets. The distinct central reference range uses 2,000 uniform label permutations on each fixed score vector, retaining class counts and sharing permutations across states. Neither quantifies variation over training runs. Correlations are Spearman coefficients against capped jet mass and against the same initialization’s scores. No p-values, adjusted significance tests or population-level claim are made. [Definitions and sources](../standardized-methods-review.md) · [Implementation](../../src/collider_ml/evaluation/controls.py)

| Cell | Step | B AUC [95% CI] | Permuted labels, mean [central 95%] | NLL [95% CI] | NLL − ln 2 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0.360922 [0.354863, 0.367259] | 0.49991 [0.49334, 0.50610] | 0.769747 [0.769677, 0.769820] | +0.076599 | 0.285763 |
| 1 | 1000 | 0.264626 [0.259262, 0.270000] | 0.49996 [0.49368, 0.50641] | 0.693556 [0.693545, 0.693567] | +0.000409 | 0.250204 |
| 1 | 2000 | 0.432102 [0.425744, 0.438387] | 0.50001 [0.49394, 0.50637] | 0.693126 [0.693125, 0.693128] | -0.000021 | 0.249990 |
| 2 | 0 | 0.360922 [0.354863, 0.367259] | 0.49991 [0.49334, 0.50610] | 0.769747 [0.769677, 0.769820] | +0.076599 | 0.285763 |
| 2 | 1000 | 0.648834 [0.643040, 0.654643] | 0.50000 [0.49363, 0.50613] | 0.692533 [0.692505, 0.692562] | -0.000614 | 0.249693 |
| 2 | 2000 | 0.648589 [0.643193, 0.654495] | 0.50000 [0.49365, 0.50626] | 0.692867 [0.692855, 0.692878] | -0.000280 | 0.249860 |
| 3 | 0 | 0.360922 [0.354863, 0.367259] | 0.49991 [0.49334, 0.50610] | 0.769747 [0.769677, 0.769820] | +0.076599 | 0.285763 |
| 3 | 1000 | 0.446111 [0.439931, 0.452501] | 0.49998 [0.49380, 0.50618] | 0.693751 [0.693730, 0.693771] | +0.000603 | 0.250302 |
| 3 | 2000 | 0.648858 [0.642870, 0.654951] | 0.50006 [0.49373, 0.50635] | 0.692875 [0.692866, 0.692884] | -0.000272 | 0.249864 |
| 4 | 0 | 0.360922 [0.354863, 0.367259] | 0.49991 [0.49334, 0.50610] | 0.769747 [0.769677, 0.769820] | +0.076599 | 0.285763 |
| 4 | 1000 | 0.737048 [0.731901, 0.742429] | 0.50009 [0.49393, 0.50618] | 0.692922 [0.692917, 0.692927] | -0.000225 | 0.249888 |
| 4 | 2000 | 0.612589 [0.606109, 0.619088] | 0.50007 [0.49383, 0.50645] | 0.692899 [0.692891, 0.692906] | -0.000249 | 0.249876 |
| 5 | 0 | 0.360922 [0.354863, 0.367259] | 0.49991 [0.49334, 0.50610] | 0.769747 [0.769677, 0.769820] | +0.076599 | 0.285763 |
| 5 | 1000 | 0.697942 [0.692468, 0.703733] | 0.50004 [0.49380, 0.50632] | 0.693097 [0.693082, 0.693111] | -0.000051 | 0.249975 |
| 5 | 2000 | 0.421187 [0.414973, 0.427285] | 0.49999 [0.49365, 0.50652] | 0.693171 [0.693167, 0.693176] | +0.000024 | 0.250012 |
| 6 | 0 | 0.304111 [0.298171, 0.309908] | 0.49991 [0.49354, 0.50630] | 0.695378 [0.695325, 0.695430] | +0.002231 | 0.251113 |
| 6 | 1000 | 0.600950 [0.594731, 0.607127] | 0.50006 [0.49373, 0.50627] | 0.693339 [0.693329, 0.693348] | +0.000191 | 0.250096 |
| 6 | 2000 | 0.353346 [0.347300, 0.359528] | 0.49993 [0.49370, 0.50617] | 0.693470 [0.693457, 0.693482] | +0.000323 | 0.250161 |
| 7 | 0 | 0.679078 [0.672987, 0.685232] | 0.50008 [0.49375, 0.50654] | 0.698628 [0.698546, 0.698715] | +0.005481 | 0.252720 |
| 7 | 1000 | 0.590770 [0.584153, 0.597002] | 0.50007 [0.49368, 0.50651] | 0.692865 [0.692854, 0.692877] | -0.000282 | 0.249859 |
| 7 | 2000 | 0.581017 [0.574480, 0.587124] | 0.50007 [0.49371, 0.50642] | 0.692917 [0.692903, 0.692931] | -0.000230 | 0.249885 |
| 8 | 0 | 0.701926 [0.696209, 0.707743] | 0.50009 [0.49362, 0.50648] | 0.694149 [0.694123, 0.694174] | +0.001002 | 0.250501 |
| 8 | 1000 | 0.607960 [0.601773, 0.614110] | 0.50004 [0.49365, 0.50650] | 0.693008 [0.693003, 0.693013] | -0.000139 | 0.249930 |
| 8 | 2000 | 0.316607 [0.310785, 0.322543] | 0.49995 [0.49374, 0.50623] | 0.693472 [0.693467, 0.693476] | +0.000324 | 0.250162 |
| 9 | 0 | 0.336775 [0.330607, 0.342973] | 0.49992 [0.49350, 0.50620] | 0.710121 [0.710057, 0.710184] | +0.016974 | 0.258374 |
| 9 | 1000 | 0.671877 [0.665829, 0.677929] | 0.50009 [0.49372, 0.50645] | 0.693067 [0.693056, 0.693079] | -0.000080 | 0.249960 |
| 9 | 2000 | 0.407009 [0.400872, 0.412908] | 0.49999 [0.49356, 0.50659] | 0.693346 [0.693334, 0.693358] | +0.000199 | 0.250100 |

| Cell | Step | B accuracy [95% CI] | Fraction called top | SD log odds | ρ mass | ρ initialization |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.016874 | -0.4820 | +1.0000 |
| 1 | 1000 | 0.507062 [0.507062, 0.507062] | 1.0000 | 0.002257 | -0.4706 | +0.3917 |
| 1 | 2000 | 0.507062 [0.507062, 0.507062] | 1.0000 | 0.000282 | -0.0931 | +0.0442 |
| 2 | 0 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.016874 | -0.4820 | +1.0000 |
| 2 | 1000 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.005460 | +0.4154 | -0.8093 |
| 2 | 2000 | 0.597938 [0.592624, 0.603250] | 0.4422 | 0.002201 | +0.3361 | -0.6351 |
| 3 | 0 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.016874 | -0.4820 | +1.0000 |
| 3 | 1000 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.003770 | -0.1790 | +0.5448 |
| 3 | 2000 | 0.507188 [0.507094, 0.507313] | 0.9999 | 0.001687 | +0.4893 | -0.9413 |
| 4 | 0 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.016874 | -0.4820 | +1.0000 |
| 4 | 1000 | 0.527531 [0.525937, 0.529094] | 0.9779 | 0.001027 | +0.5504 | -0.7241 |
| 4 | 2000 | 0.507062 [0.507062, 0.507062] | 1.0000 | 0.001309 | +0.4895 | -0.8626 |
| 5 | 0 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.016874 | -0.4820 | +1.0000 |
| 5 | 1000 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.002861 | +0.4959 | -0.7768 |
| 5 | 2000 | 0.507062 [0.507062, 0.507062] | 1.0000 | 0.000821 | -0.2158 | +0.5448 |
| 6 | 0 | 0.507062 [0.507062, 0.507062] | 1.0000 | 0.009717 | -0.6051 | +1.0000 |
| 6 | 1000 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.001829 | +0.2930 | -0.7298 |
| 6 | 2000 | 0.387625 [0.382343, 0.393001] | 0.4778 | 0.002347 | -0.4745 | +0.8478 |
| 7 | 0 | 0.507062 [0.507062, 0.507062] | 1.0000 | 0.014824 | +0.5988 | +1.0000 |
| 7 | 1000 | 0.507062 [0.507062, 0.507062] | 1.0000 | 0.002017 | +0.4368 | +0.9146 |
| 7 | 2000 | 0.591938 [0.587688, 0.596127] | 0.8159 | 0.002528 | +0.4084 | +0.8421 |
| 8 | 0 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.004961 | +0.5973 | +1.0000 |
| 8 | 1000 | 0.507062 [0.507062, 0.507062] | 1.0000 | 0.000887 | +0.1736 | +0.2673 |
| 8 | 2000 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.000897 | -0.5673 | -0.7910 |
| 9 | 0 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.013107 | -0.5694 | +1.0000 |
| 9 | 1000 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.002219 | +0.5479 | -0.9302 |
| 9 | 2000 | 0.430969 [0.425719, 0.436251] | 0.4900 | 0.002146 | -0.3503 | +0.6968 |

### Why can a ranking below chance have lower log loss?

This is a **post hoc arithmetic check**. Panel B contains 16,226 positives among 32,000 jets. The fraction $q=16226/32000=0.5070625$ minimizes empirical loss among constant predictions on B. For a constant probability $p$, the mean log loss is $-q\log p-(1-q)\log(1-p)$ and the Brier score is $q(1-q)+(p-q)^2$. Substituting $p=q$ gives 0.6930474 nats and 0.2499501. This reference uses B labels and is unavailable for prediction on unseen data. It entered neither training nor checkpoint selection. [Proper scoring rules](https://doi.org/10.1198/016214506000001437) ([Gneiting and Raftery](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf))

For example, the shared first fit at step 2,000 has AUC 0.432102, mean log loss 0.6931263 and predicts class one for 100.00% of jets. Changing the reference alters the size or sign of the score difference. Predicting one class for every jet fixes accuracy in a bootstrap that holds class counts fixed, even when the probabilities and ranks vary.

All differences below subtract the indicated constant from the fixed endpoint on B. Lower loss is better. The positive prediction fraction uses the zero log-odds threshold.

| Cell | AUC | Predicted positive | ΔNLL vs ½ | ΔNLL vs q | ΔBrier vs ½ | ΔBrier vs q |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.432102 | 1.000000 | -0.0000209 | +0.0000788 | -0.0000105 | +0.0000394 |
| 2 | 0.648589 | 0.442250 | -0.0002801 | -0.0001804 | -0.0001401 | -0.0000902 |
| 3 | 0.648858 | 0.999875 | -0.0002718 | -0.0001721 | -0.0001359 | -0.0000860 |
| 4 | 0.612589 | 1.000000 | -0.0002487 | -0.0001489 | -0.0001243 | -0.0000745 |
| 5 | 0.421187 | 1.000000 | +0.0000239 | +0.0001237 | +0.0000120 | +0.0000619 |
| 6 | 0.353346 | 0.477812 | +0.0003225 | +0.0004223 | +0.0001613 | +0.0002111 |
| 7 | 0.581017 | 0.815875 | -0.0002305 | -0.0001307 | -0.0001152 | -0.0000654 |
| 8 | 0.316607 | 0.000000 | +0.0003245 | +0.0004242 | +0.0001622 | +0.0002121 |
| 9 | 0.407009 | 0.490031 | +0.0001990 | +0.0002988 | +0.0000995 | +0.0001494 |

## Which targets drove the first update?

On the first optimizer batch, only the shuffled labels matched both logged loss and gradient norm within tolerance in 9/9 fits. Both assignments matched in 0, and the shuffled targets missed at least one tolerance in 0. Replaying the released states on A and B reproduced both logits exactly for 1,728,000 of 1,728,000 predictions with 0 class changes. Jets recur across states. This check cannot certify the targets of every update or the historical fit.

The [verification plan](control-replay-plan.md) was written after the first assessments. It compares training logs with an eager recalculation on the first batch, holding initial weights, jets and order fixed. Assigned uses the permuted target. Original uses the true target for the same forward pass. CE is mean cross-entropy in nats. Norm is the Euclidean gradient norm before clipping. Differences are absolute. A match requires both tolerances from the plan.

| Cell | Target | Logged CE | Eager CE | Δ CE | Logged norm | Eager norm | Δ norm | Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | assigned | 0.779610 | 0.779607 | 2.94e-06 | 8.74980 | 8.74984 | 4.06e-05 | yes |
| 1 | original | 0.779610 | 0.806053 | 0.0264 | 8.74980 | 10.59582 | 1.85 | no |
| 2 | assigned | 0.779590 | 0.779594 | 4.38e-06 | 8.68360 | 8.68355 | 4.8e-05 | yes |
| 2 | original | 0.779590 | 0.806053 | 0.0265 | 8.68360 | 10.59582 | 1.91 | no |
| 3 | assigned | 0.715380 | 0.715378 | 1.94e-06 | 5.05800 | 5.05800 | 2.38e-06 | yes |
| 3 | original | 0.715380 | 0.806053 | 0.0907 | 5.05800 | 10.59582 | 5.54 | no |
| 4 | assigned | 0.751210 | 0.751205 | 4.69e-06 | 7.22020 | 7.22018 | 2.43e-05 | yes |
| 4 | original | 0.751210 | 0.806053 | 0.0548 | 7.22020 | 10.59582 | 3.38 | no |
| 5 | assigned | 0.792010 | 0.792010 | 4.53e-07 | 9.48780 | 9.48780 | 4.71e-06 | yes |
| 5 | original | 0.792010 | 0.806053 | 0.014 | 9.48780 | 10.59582 | 1.11 | no |
| 6 | assigned | 0.692420 | 0.692422 | 2.05e-06 | 0.98350 | 0.98347 | 2.7e-05 | yes |
| 6 | original | 0.692420 | 0.697997 | 0.00558 | 0.98350 | 1.93713 | 0.954 | no |
| 7 | assigned | 0.701650 | 0.701648 | 1.73e-06 | 3.76070 | 3.76067 | 3.37e-05 | yes |
| 7 | original | 0.701650 | 0.712729 | 0.0111 | 3.76070 | 6.11978 | 2.36 | no |
| 8 | assigned | 0.687400 | 0.687399 | 1.16e-06 | 3.00100 | 3.00101 | 9.06e-06 | yes |
| 8 | original | 0.687400 | 0.697322 | 0.00992 | 3.00100 | 4.86526 | 1.86 | no |
| 9 | assigned | 0.700200 | 0.700201 | 1.36e-06 | 4.24480 | 4.24479 | 1.33e-05 | yes |
| 9 | original | 0.700200 | 0.724692 | 0.0245 | 4.24480 | 9.82417 | 5.58 | no |

The largest difference from the separate FP64 binary loss identity across all microbatches and assignments was 6.35e-08 nats. The complete sequence of consumed row IDs and digest of their assigned targets provide additional checks. Reproducing two summary statistics does not identify a unique gradient vector or prove the absence of leakage.

## Do the released control weights reproduce the predictions?

[Pinned tensor states](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/c3ea8794e942b21139342af22346f03c4f0363fd) · [Verification program](../../scripts/audit_controls.py) · [Comparisons](../../results/controls/replay.json) · [Changed logits](../../results/controls/replay.npz)

Hardware was NVIDIA GeForce RTX 5070 Laptop GPU with PyTorch 2.11.0+cu128. The second column counts rows whose assigned class differed from the original in the first batch. Exact rows match both logits. Flips count changed hard decisions. The last three differences are maximum absolute changes across the checked panels and states, with mass checked only on B. The fixed decision and probability thresholds flagged 0 prediction rows for inspection. Wall times include retrieving the state files and executing the first-batch check on each run.

| Cell | Targets changed | Exact rows | Flips | Δ probability | Δ AUC | Δ mass (GeV) | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 60/128 | 192,000/192,000 | 0 | 0 | 0 | 2.64e-12 | 128.64 |
| 2 | 66/128 | 192,000/192,000 | 0 | 0 | 0 | 2.64e-12 | 124.51 |
| 3 | 73/128 | 192,000/192,000 | 0 | 0 | 0 | 2.64e-12 | 124.45 |
| 4 | 61/128 | 192,000/192,000 | 0 | 0 | 0 | 2.64e-12 | 125.08 |
| 5 | 66/128 | 192,000/192,000 | 0 | 0 | 0 | 2.64e-12 | 125.37 |
| 6 | 70/128 | 192,000/192,000 | 0 | 0 | 0 | 2.64e-12 | 124.68 |
| 7 | 74/128 | 192,000/192,000 | 0 | 0 | 0 | 2.64e-12 | 290.36 |
| 8 | 64/128 | 192,000/192,000 | 0 | 0 | 0 | 2.64e-12 | 122.14 |
| 9 | 53/128 | 192,000/192,000 | 0 | 0 | 0 | 2.64e-12 | 122.37 |

## Resource observations

Local NVIDIA GeForce RTX 5070 Laptop GPU. No cloud cost. Fit wall time includes data preparation, checkpointing and the initial-state A replay. The training timer excludes setup and initial graph capture. The assessment timer includes uncertainty calculation. Peak allocation is the PyTorch high-water mark. Reservation, host RAM maxima and mean system CPU are sampled. Power and energy cost were not measured for each fit. A start step of zero means the fit was launched from initialization.

| Cell | Resumed at | Training s | Peak allocated GiB | Max sampled reserved GiB | Host RAM GiB | Mean CPU % | B peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 498.6 | 2.24 | 4.51 | 22.98 | 21.6 | 0.657 |
| 2 | 0 | 497.8 | 2.24 | 4.51 | 22.68 | 22.5 | 0.657 |
| 3 | 0 | 492.6 | 2.24 | 4.51 | 23.14 | 27.8 | 0.657 |
| 4 | 0 | 491.2 | 2.24 | 4.51 | 22.76 | 23.3 | 0.657 |
| 5 | 0 | 491.9 | 2.24 | 4.51 | 23.37 | 24.7 | 0.657 |
| 6 | 0 | 484.5 | 2.24 | 4.51 | 25.66 | 25.1 | 0.657 |
| 7 | 0 | 482.5 | 2.24 | 4.51 | 24.08 | 25.7 | 0.657 |
| 8 | 0 | 485.9 | 2.24 | 4.51 | 24.27 | 32.7 | 0.657 |
| 9 | 0 | 482.0 | 2.24 | 4.51 | 24.60 | 36.4 | 0.657 |

[Tensor states and examples](https://huggingface.co/BurnyCoder/collider-ml-validation-controls) · [Model collection](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb)

## Threats to inference

This is a fixed, short, one-dataset follow-up prompted by an anomalous control. The two slices share one cell. The training seed changes both model initialization and batch order. There is no full factorial interaction estimate. Panel B is outside this selection decision, within a previously used validation split. Jet fingerprints cannot establish event independence. Conditional uncertainty can understate variation when related events remain. Recurrence would refute a general guarantee of chance ranking under this intervention. It could not prove the absence of leakage or explain the original score uniquely. The architecture hypotheses still require fresh, controlled comparisons.
