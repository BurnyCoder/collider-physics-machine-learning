# Shuffled training labels · cell 7

[Original settings](../../../configs/t1_c1a_top.yaml) · [Raw record](../../../results/controls/validation_c1a_s1_p1337.json) · [Protocol](../../reviews/validation-control-protocol.md) · [All trajectories](../../reviews/validation-controls.md) · [Tensor states](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s1_p1337) · [Learnings](learnings.md)

Use the target assignment from cell 1 and change the training seed. Initialization and optimizer input order vary together.

Training seed 1, permutation seed 1337. The original C1a horizon, optimizer, cross-entropy objective and Top inputs are fixed for comparison. No hyperparameter search. The [methods](../../standardized-methods-review.md) distinguish label shuffling during fitting and evaluation. The [reproduction guide](../../../docs/reproducibility.md#reproduce-the-shuffled-training-label-diagnostic) describes the two commands.

Panel A chose step 1,000. Repeating selection after filtering A chose step 1,000. Only the original choice supplies the selected checkpoint.

| Cell | A at 0 | A at 1000 | A at 2000 | Chosen | Filtered choice | Selected B | B selected − final [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 0.678035 | 0.584614 | 0.573185 | 1000 | 1000 | 0.590770 | +0.009753 [+0.008219, +0.011272] |

| Cell | Rows | Count | Original top | Assigned top | Agreement | Pearson r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | full | 1,211,000 | 605,477 | 605,477 | 0.499736 | -0.000528 |
| 7 | consumed | 256,000 | 128,278 | 128,108 | 0.500031 | +0.000061 |

| Cell | Resumed at | Training s | Peak allocated GiB | Max sampled reserved GiB | Host RAM GiB | Mean CPU % | B peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 0 | 482.5 | 2.24 | 4.51 | 24.08 | 25.7 | 0.657 |

### Example predictions on the first panel A jets

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | 20 | 29.41 | 0.56358 | 0.50431 | 0.49976 |
| 1 | QCD | 41 | 157.05 | 0.57102 | 0.50513 | 0.50059 |
| 2 | QCD | 43 | 226.97 | 0.57037 | 0.50456 | 0.49994 |
| 3 | QCD | 71 | 96.67 | 0.57400 | 0.50540 | 0.50086 |

### Assessment outside selection

The intervals resample B jets at fixed weights and selection. Label permutations hold the scores fixed. ρ denotes Spearman correlation. All examples use the first eligible rows in order.

| Cell | Step | B AUC [95% CI] | Permuted labels, mean [central 95%] | NLL [95% CI] | NLL − ln 2 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 0 | 0.679078 [0.672987, 0.685232] | 0.50008 [0.49375, 0.50654] | 0.698628 [0.698546, 0.698715] | +0.005481 | 0.252720 |
| 7 | 1000 | 0.590770 [0.584153, 0.597002] | 0.50007 [0.49368, 0.50651] | 0.692865 [0.692854, 0.692877] | -0.000282 | 0.249859 |
| 7 | 2000 | 0.581017 [0.574480, 0.587124] | 0.50007 [0.49371, 0.50642] | 0.692917 [0.692903, 0.692931] | -0.000230 | 0.249885 |

| Cell | Step | B accuracy [95% CI] | Fraction called top | SD log odds | ρ mass | ρ initialization |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 0 | 0.507062 [0.507062, 0.507062] | 1.0000 | 0.014824 | +0.5988 | +1.0000 |
| 7 | 1000 | 0.507062 [0.507062, 0.507062] | 1.0000 | 0.002017 | +0.4368 | +0.9146 |
| 7 | 2000 | 0.591938 [0.587688, 0.596127] | 0.8159 | 0.002528 | +0.4084 | +0.8421 |

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32000 | Top | 46 | 182.95 | 0.57113 | 0.50473 | 0.49997 |
| 32001 | Top | 62 | 190.42 | 0.57308 | 0.50539 | 0.50085 |
| 32002 | Top | 41 | 166.20 | 0.57055 | 0.50485 | 0.50034 |
| 32003 | Top | 30 | 166.61 | 0.56810 | 0.50442 | 0.49974 |
