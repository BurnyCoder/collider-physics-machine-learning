# Shuffled training labels · cell 2

[Original settings](../../../configs/t1_c1a_top.yaml) · [Raw record](../../../results/controls/validation_c1a_s42_p1338.json) · [Protocol](../../reviews/validation-control-protocol.md) · [All trajectories](../../reviews/validation-controls.md) · [Tensor states](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s42_p1338) · [Learnings](learnings.md)

Change the shuffled training targets alone relative to cell 1. Check that the initial weights and consumed input order match.

Training seed 42, permutation seed 1338. The original C1a horizon, optimizer, cross-entropy objective and Top inputs are fixed for comparison. No hyperparameter search. The [methods](../../standardized-methods-review.md) distinguish label shuffling during fitting and evaluation. The [reproduction guide](../../../docs/reproducibility.md#reproduce-the-shuffled-training-label-diagnostic) describes the two commands.

Panel A chose step 2,000. Repeating selection after filtering A chose step 2,000. Only the original choice supplies the selected checkpoint.

| Cell | A at 0 | A at 1000 | A at 2000 | Chosen | Filtered choice | Selected B | B selected − final [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.363631 | 0.648553 | 0.649247 | 2000 | 2000 | 0.648589 | +0.000000 [+0.000000, +0.000000] |

| Cell | Rows | Count | Original top | Assigned top | Agreement | Pearson r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | full | 1,211,000 | 605,477 | 605,477 | 0.499635 | -0.000730 |
| 2 | consumed | 256,000 | 128,078 | 127,907 | 0.500652 | +0.001305 |

| Cell | Resumed at | Training s | Peak allocated GiB | Max sampled reserved GiB | Host RAM GiB | Mean CPU % | B peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0 | 497.8 | 2.24 | 4.51 | 22.68 | 22.5 | 0.657 |

### Example predictions on the first panel A jets

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | 20 | 29.41 | 0.32563 | 0.49496 | 0.49988 |
| 1 | QCD | 41 | 157.05 | 0.32010 | 0.49481 | 0.49928 |
| 2 | QCD | 43 | 226.97 | 0.32089 | 0.49571 | 0.50024 |
| 3 | QCD | 71 | 96.67 | 0.31758 | 0.49722 | 0.50007 |

### Assessment outside selection

The intervals resample B jets at fixed weights and selection. Label permutations hold the scores fixed. ρ denotes Spearman correlation. All examples use the first eligible rows in order.

| Cell | Step | B AUC [95% CI] | Permuted labels, mean [central 95%] | NLL [95% CI] | NLL − ln 2 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0 | 0.360922 [0.354863, 0.367259] | 0.49991 [0.49334, 0.50610] | 0.769747 [0.769677, 0.769820] | +0.076599 | 0.285763 |
| 2 | 1000 | 0.648834 [0.643040, 0.654643] | 0.50000 [0.49363, 0.50613] | 0.692533 [0.692505, 0.692562] | -0.000614 | 0.249693 |
| 2 | 2000 | 0.648589 [0.643193, 0.654495] | 0.50000 [0.49365, 0.50626] | 0.692867 [0.692855, 0.692878] | -0.000280 | 0.249860 |

| Cell | Step | B accuracy [95% CI] | Fraction called top | SD log odds | ρ mass | ρ initialization |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.016874 | -0.4820 | +1.0000 |
| 2 | 1000 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.005460 | +0.4154 | -0.8093 |
| 2 | 2000 | 0.597938 [0.592624, 0.603250] | 0.4422 | 0.002201 | +0.3361 | -0.6351 |

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32000 | Top | 46 | 182.95 | 0.31981 | 0.49574 | 0.49990 |
| 32001 | Top | 62 | 190.42 | 0.31868 | 0.49734 | 0.50032 |
| 32002 | Top | 41 | 166.20 | 0.32027 | 0.49609 | 0.50040 |
| 32003 | Top | 30 | 166.61 | 0.32274 | 0.49439 | 0.49947 |
