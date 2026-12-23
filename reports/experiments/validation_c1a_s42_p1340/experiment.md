# Shuffled training labels · cell 4

[Original settings](../../../configs/t1_c1a_top.yaml) · [Raw record](../../../results/controls/validation_c1a_s42_p1340.json) · [Protocol](../../reviews/validation-control-protocol.md) · [All trajectories](../../reviews/validation-controls.md) · [Tensor states](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s42_p1340) · [Learnings](learnings.md)

Change the shuffled training targets alone relative to cell 1. Check that the initial weights and consumed input order match.

Training seed 42, permutation seed 1340. The original C1a horizon, optimizer, cross-entropy objective and Top inputs are fixed for comparison. No hyperparameter search. The [methods](../../standardized-methods-review.md) distinguish label shuffling during fitting and evaluation. The [reproduction guide](../../../docs/reproducibility.md#reproduce-the-shuffled-training-label-diagnostic) describes the two commands.

Panel A chose step 1,000. Repeating selection after filtering A chose step 1,000. Only the original choice supplies the selected checkpoint.

| Cell | A at 0 | A at 1000 | A at 2000 | Chosen | Filtered choice | Selected B | B selected − final [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.363631 | 0.739995 | 0.609582 | 1000 | 1000 | 0.737048 | +0.124459 [+0.118464, +0.130546] |

| Cell | Rows | Count | Original top | Assigned top | Agreement | Pearson r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | full | 1,211,000 | 605,477 | 605,477 | 0.500322 | +0.000644 |
| 4 | consumed | 256,000 | 128,078 | 128,198 | 0.500180 | +0.000358 |

| Cell | Resumed at | Training s | Peak allocated GiB | Max sampled reserved GiB | Host RAM GiB | Mean CPU % | B peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0 | 491.2 | 2.24 | 4.51 | 22.76 | 23.3 | 0.657 |

### Example predictions on the first panel A jets

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | 20 | 29.41 | 0.32563 | 0.50030 | 0.50456 |
| 1 | QCD | 41 | 157.05 | 0.32010 | 0.50054 | 0.50538 |
| 2 | QCD | 43 | 226.97 | 0.32089 | 0.50075 | 0.50513 |
| 3 | QCD | 71 | 96.67 | 0.31758 | 0.50070 | 0.50563 |

### Assessment outside selection

The intervals resample B jets at fixed weights and selection. Label permutations hold the scores fixed. ρ denotes Spearman correlation. All examples use the first eligible rows in order.

| Cell | Step | B AUC [95% CI] | Permuted labels, mean [central 95%] | NLL [95% CI] | NLL − ln 2 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0 | 0.360922 [0.354863, 0.367259] | 0.49991 [0.49334, 0.50610] | 0.769747 [0.769677, 0.769820] | +0.076599 | 0.285763 |
| 4 | 1000 | 0.737048 [0.731901, 0.742429] | 0.50009 [0.49393, 0.50618] | 0.692922 [0.692917, 0.692927] | -0.000225 | 0.249888 |
| 4 | 2000 | 0.612589 [0.606109, 0.619088] | 0.50007 [0.49383, 0.50645] | 0.692899 [0.692891, 0.692906] | -0.000249 | 0.249876 |

| Cell | Step | B accuracy [95% CI] | Fraction called top | SD log odds | ρ mass | ρ initialization |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.016874 | -0.4820 | +1.0000 |
| 4 | 1000 | 0.527531 [0.525937, 0.529094] | 0.9779 | 0.001027 | +0.5504 | -0.7241 |
| 4 | 2000 | 0.507062 [0.507062, 0.507062] | 1.0000 | 0.001309 | +0.4895 | -0.8626 |

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32000 | Top | 46 | 182.95 | 0.31981 | 0.50095 | 0.50514 |
| 32001 | Top | 62 | 190.42 | 0.31868 | 0.50086 | 0.50554 |
| 32002 | Top | 41 | 166.20 | 0.32027 | 0.50075 | 0.50515 |
| 32003 | Top | 30 | 166.61 | 0.32274 | 0.50073 | 0.50492 |
