# Shuffled training labels · cell 8

[Original settings](../../../configs/t1_c1a_top.yaml) · [Raw record](../../../results/controls/validation_c1a_s2_p1337.json) · [Protocol](../../reviews/validation-control-protocol.md) · [All trajectories](../../reviews/validation-controls.md) · [Tensor states](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s2_p1337) · [Learnings](learnings.md)

Use the target assignment from cell 1 and change the training seed. Initialization and optimizer input order vary together.

Training seed 2, permutation seed 1337. The original C1a horizon, optimizer, cross-entropy objective and Top inputs are fixed for comparison. No hyperparameter search. The [methods](../../standardized-methods-review.md) distinguish label shuffling during fitting and evaluation. The [reproduction guide](../../../docs/reproducibility.md#reproduce-the-shuffled-training-label-diagnostic) describes the two commands.

Panel A chose step 1,000. Repeating selection after filtering A chose step 1,000. Only the original choice supplies the selected checkpoint.

| Cell | A at 0 | A at 1000 | A at 2000 | Chosen | Filtered choice | Selected B | B selected − final [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.704411 | 0.612332 | 0.318532 | 1000 | 1000 | 0.607960 | +0.291353 [+0.282676, +0.300751] |

| Cell | Rows | Count | Original top | Assigned top | Agreement | Pearson r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | full | 1,211,000 | 605,477 | 605,477 | 0.499736 | -0.000528 |
| 8 | consumed | 256,000 | 128,138 | 128,081 | 0.499715 | -0.000571 |

| Cell | Resumed at | Training s | Peak allocated GiB | Max sampled reserved GiB | Host RAM GiB | Mean CPU % | B peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0 | 485.9 | 2.24 | 4.51 | 24.27 | 32.7 | 0.657 |

### Example predictions on the first panel A jets

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | 20 | 29.41 | 0.47332 | 0.50454 | 0.49571 |
| 1 | QCD | 41 | 157.05 | 0.47538 | 0.50432 | 0.49536 |
| 2 | QCD | 43 | 226.97 | 0.47568 | 0.50484 | 0.49536 |
| 3 | QCD | 71 | 96.67 | 0.47671 | 0.50465 | 0.49523 |

### Assessment outside selection

The intervals resample B jets at fixed weights and selection. Label permutations hold the scores fixed. ρ denotes Spearman correlation. All examples use the first eligible rows in order.

| Cell | Step | B AUC [95% CI] | Permuted labels, mean [central 95%] | NLL [95% CI] | NLL − ln 2 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0 | 0.701926 [0.696209, 0.707743] | 0.50009 [0.49362, 0.50648] | 0.694149 [0.694123, 0.694174] | +0.001002 | 0.250501 |
| 8 | 1000 | 0.607960 [0.601773, 0.614110] | 0.50004 [0.49365, 0.50650] | 0.693008 [0.693003, 0.693013] | -0.000139 | 0.249930 |
| 8 | 2000 | 0.316607 [0.310785, 0.322543] | 0.49995 [0.49374, 0.50623] | 0.693472 [0.693467, 0.693476] | +0.000324 | 0.250162 |

| Cell | Step | B accuracy [95% CI] | Fraction called top | SD log odds | ρ mass | ρ initialization |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.004961 | +0.5973 | +1.0000 |
| 8 | 1000 | 0.507062 [0.507062, 0.507062] | 1.0000 | 0.000887 | +0.1736 | +0.2673 |
| 8 | 2000 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.000897 | -0.5673 | -0.7910 |

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32000 | Top | 46 | 182.95 | 0.47616 | 0.50477 | 0.49542 |
| 32001 | Top | 62 | 190.42 | 0.47632 | 0.50459 | 0.49519 |
| 32002 | Top | 41 | 166.20 | 0.47553 | 0.50469 | 0.49525 |
| 32003 | Top | 30 | 166.61 | 0.47480 | 0.50465 | 0.49558 |
