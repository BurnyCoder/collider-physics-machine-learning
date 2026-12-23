# Shuffled training labels · cell 3

[Original settings](../../../configs/t1_c1a_top.yaml) · [Raw record](../../../results/controls/validation_c1a_s42_p1339.json) · [Protocol](../../reviews/validation-control-protocol.md) · [All trajectories](../../reviews/validation-controls.md) · [Tensor states](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s42_p1339) · [Learnings](learnings.md)

Change the shuffled training targets alone relative to cell 1. Check that the initial weights and consumed input order match.

Training seed 42, permutation seed 1339. The original C1a horizon, optimizer, cross-entropy objective and Top inputs are fixed for comparison. No hyperparameter search. The [methods](../../standardized-methods-review.md) distinguish label shuffling during fitting and evaluation. The [reproduction guide](../../../docs/reproducibility.md#reproduce-the-shuffled-training-label-diagnostic) describes the two commands.

Panel A chose step 2,000. Repeating selection after filtering A chose step 2,000. Only the original choice supplies the selected checkpoint.

| Cell | A at 0 | A at 1000 | A at 2000 | Chosen | Filtered choice | Selected B | B selected − final [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.363631 | 0.453092 | 0.644141 | 2000 | 2000 | 0.648858 | +0.000000 [+0.000000, +0.000000] |

| Cell | Rows | Count | Original top | Assigned top | Agreement | Pearson r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | full | 1,211,000 | 605,477 | 605,477 | 0.499908 | -0.000185 |
| 3 | consumed | 256,000 | 128,078 | 128,436 | 0.500047 | +0.000092 |

| Cell | Resumed at | Training s | Peak allocated GiB | Max sampled reserved GiB | Host RAM GiB | Mean CPU % | B peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 0 | 492.6 | 2.24 | 4.51 | 23.14 | 27.8 | 0.657 |

### Example predictions on the first panel A jets

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | 20 | 29.41 | 0.32563 | 0.49062 | 0.50168 |
| 1 | QCD | 41 | 157.05 | 0.32010 | 0.49066 | 0.50203 |
| 2 | QCD | 43 | 226.97 | 0.32089 | 0.49015 | 0.50196 |
| 3 | QCD | 71 | 96.67 | 0.31758 | 0.49024 | 0.50253 |

### Assessment outside selection

The intervals resample B jets at fixed weights and selection. Label permutations hold the scores fixed. ρ denotes Spearman correlation. All examples use the first eligible rows in order.

| Cell | Step | B AUC [95% CI] | Permuted labels, mean [central 95%] | NLL [95% CI] | NLL − ln 2 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 0 | 0.360922 [0.354863, 0.367259] | 0.49991 [0.49334, 0.50610] | 0.769747 [0.769677, 0.769820] | +0.076599 | 0.285763 |
| 3 | 1000 | 0.446111 [0.439931, 0.452501] | 0.49998 [0.49380, 0.50618] | 0.693751 [0.693730, 0.693771] | +0.000603 | 0.250302 |
| 3 | 2000 | 0.648858 [0.642870, 0.654951] | 0.50006 [0.49373, 0.50635] | 0.692875 [0.692866, 0.692884] | -0.000272 | 0.249864 |

| Cell | Step | B accuracy [95% CI] | Fraction called top | SD log odds | ρ mass | ρ initialization |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 0 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.016874 | -0.4820 | +1.0000 |
| 3 | 1000 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.003770 | -0.1790 | +0.5448 |
| 3 | 2000 | 0.507188 [0.507094, 0.507313] | 0.9999 | 0.001687 | +0.4893 | -0.9413 |

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32000 | Top | 46 | 182.95 | 0.31981 | 0.49048 | 0.50205 |
| 32001 | Top | 62 | 190.42 | 0.31868 | 0.49001 | 0.50234 |
| 32002 | Top | 41 | 166.20 | 0.32027 | 0.48920 | 0.50216 |
| 32003 | Top | 30 | 166.61 | 0.32274 | 0.49058 | 0.50171 |
