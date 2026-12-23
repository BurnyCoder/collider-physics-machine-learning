# Shuffled training labels · cell 5

[Original settings](../../../configs/t1_c1a_top.yaml) · [Raw record](../../../results/controls/validation_c1a_s42_p1341.json) · [Protocol](../../reviews/validation-control-protocol.md) · [All trajectories](../../reviews/validation-controls.md) · [Tensor states](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s42_p1341) · [Learnings](learnings.md)

Change the shuffled training targets alone relative to cell 1. Check that the initial weights and consumed input order match.

Training seed 42, permutation seed 1341. The original C1a horizon, optimizer, cross-entropy objective and Top inputs are fixed for comparison. No hyperparameter search. The [methods](../../standardized-methods-review.md) distinguish label shuffling during fitting and evaluation. The [reproduction guide](../../../docs/reproducibility.md#reproduce-the-shuffled-training-label-diagnostic) describes the two commands.

Panel A chose step 1,000. Repeating selection after filtering A chose step 1,000. Only the original choice supplies the selected checkpoint.

| Cell | A at 0 | A at 1000 | A at 2000 | Chosen | Filtered choice | Selected B | B selected − final [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.363631 | 0.698979 | 0.424863 | 1000 | 1000 | 0.697942 | +0.276755 [+0.266412, +0.287303] |

| Cell | Rows | Count | Original top | Assigned top | Agreement | Pearson r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | full | 1,211,000 | 605,477 | 605,477 | 0.499557 | -0.000885 |
| 5 | consumed | 256,000 | 128,078 | 128,153 | 0.499355 | -0.001290 |

| Cell | Resumed at | Training s | Peak allocated GiB | Max sampled reserved GiB | Host RAM GiB | Mean CPU % | B peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0 | 491.9 | 2.24 | 4.51 | 23.37 | 24.7 | 0.657 |

### Example predictions on the first panel A jets

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | 20 | 29.41 | 0.32563 | 0.48967 | 0.50168 |
| 1 | QCD | 41 | 157.05 | 0.32010 | 0.48975 | 0.50171 |
| 2 | QCD | 43 | 226.97 | 0.32089 | 0.49044 | 0.50165 |
| 3 | QCD | 71 | 96.67 | 0.31758 | 0.49154 | 0.50171 |

### Assessment outside selection

The intervals resample B jets at fixed weights and selection. Label permutations hold the scores fixed. ρ denotes Spearman correlation. All examples use the first eligible rows in order.

| Cell | Step | B AUC [95% CI] | Permuted labels, mean [central 95%] | NLL [95% CI] | NLL − ln 2 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0 | 0.360922 [0.354863, 0.367259] | 0.49991 [0.49334, 0.50610] | 0.769747 [0.769677, 0.769820] | +0.076599 | 0.285763 |
| 5 | 1000 | 0.697942 [0.692468, 0.703733] | 0.50004 [0.49380, 0.50632] | 0.693097 [0.693082, 0.693111] | -0.000051 | 0.249975 |
| 5 | 2000 | 0.421187 [0.414973, 0.427285] | 0.49999 [0.49365, 0.50652] | 0.693171 [0.693167, 0.693176] | +0.000024 | 0.250012 |

| Cell | Step | B accuracy [95% CI] | Fraction called top | SD log odds | ρ mass | ρ initialization |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.016874 | -0.4820 | +1.0000 |
| 5 | 1000 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.002861 | +0.4959 | -0.7768 |
| 5 | 2000 | 0.507062 [0.507062, 0.507062] | 1.0000 | 0.000821 | -0.2158 | +0.5448 |

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32000 | Top | 46 | 182.95 | 0.31981 | 0.49104 | 0.50175 |
| 32001 | Top | 62 | 190.42 | 0.31868 | 0.49041 | 0.50163 |
| 32002 | Top | 41 | 166.20 | 0.32027 | 0.49020 | 0.50152 |
| 32003 | Top | 30 | 166.61 | 0.32274 | 0.48980 | 0.50175 |
