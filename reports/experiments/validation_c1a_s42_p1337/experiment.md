# Shuffled training labels · cell 1

[Original settings](../../../configs/t1_c1a_top.yaml) · [Raw record](../../../results/controls/validation_c1a_s42_p1337.json) · [Protocol](../../reviews/validation-control-protocol.md) · [All trajectories](../../reviews/validation-controls.md) · [Tensor states](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s42_p1337) · [Learnings](learnings.md)

Revisit the original seed pair under the corrected training code. The historical trajectory lacks a complete training trace.

Training seed 42, permutation seed 1337. The original C1a horizon, optimizer, cross-entropy objective and Top inputs are fixed for comparison. No hyperparameter search. The [methods](../../standardized-methods-review.md) distinguish label shuffling during fitting and evaluation. The [reproduction guide](../../../docs/reproducibility.md#reproduce-the-shuffled-training-label-diagnostic) describes the two commands.

Panel A chose step 2,000. Repeating selection after filtering A chose step 2,000. Only the original choice supplies the selected checkpoint.

| Cell | A at 0 | A at 1000 | A at 2000 | Chosen | Filtered choice | Selected B | B selected − final [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.363631 | 0.264519 | 0.426375 | 2000 | 2000 | 0.432102 | +0.000000 [+0.000000, +0.000000] |

| Cell | Rows | Count | Original top | Assigned top | Agreement | Pearson r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | full | 1,211,000 | 605,477 | 605,477 | 0.499736 | -0.000528 |
| 1 | consumed | 256,000 | 128,078 | 128,401 | 0.499676 | -0.000650 |

| Cell | Resumed at | Training s | Peak allocated GiB | Max sampled reserved GiB | Host RAM GiB | Mean CPU % | B peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 498.6 | 2.24 | 4.51 | 22.98 | 21.6 | 0.657 |

### Example predictions on the first panel A jets

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | 20 | 29.41 | 0.32563 | 0.51200 | 0.50163 |
| 1 | QCD | 41 | 157.05 | 0.32010 | 0.51277 | 0.50172 |
| 2 | QCD | 43 | 226.97 | 0.32089 | 0.51170 | 0.50158 |
| 3 | QCD | 71 | 96.67 | 0.31758 | 0.51172 | 0.50161 |

### Assessment outside selection

The intervals resample B jets at fixed weights and selection. Label permutations hold the scores fixed. ρ denotes Spearman correlation. All examples use the first eligible rows in order.

| Cell | Step | B AUC [95% CI] | Permuted labels, mean [central 95%] | NLL [95% CI] | NLL − ln 2 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0.360922 [0.354863, 0.367259] | 0.49991 [0.49334, 0.50610] | 0.769747 [0.769677, 0.769820] | +0.076599 | 0.285763 |
| 1 | 1000 | 0.264626 [0.259262, 0.270000] | 0.49996 [0.49368, 0.50641] | 0.693556 [0.693545, 0.693567] | +0.000409 | 0.250204 |
| 1 | 2000 | 0.432102 [0.425744, 0.438387] | 0.50001 [0.49394, 0.50637] | 0.693126 [0.693125, 0.693128] | -0.000021 | 0.249990 |

| Cell | Step | B accuracy [95% CI] | Fraction called top | SD log odds | ρ mass | ρ initialization |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.016874 | -0.4820 | +1.0000 |
| 1 | 1000 | 0.507062 [0.507062, 0.507062] | 1.0000 | 0.002257 | -0.4706 | +0.3917 |
| 1 | 2000 | 0.507062 [0.507062, 0.507062] | 1.0000 | 0.000282 | -0.0931 | +0.0442 |

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32000 | Top | 46 | 182.95 | 0.31981 | 0.51132 | 0.50152 |
| 32001 | Top | 62 | 190.42 | 0.31868 | 0.51205 | 0.50173 |
| 32002 | Top | 41 | 166.20 | 0.32027 | 0.51184 | 0.50160 |
| 32003 | Top | 30 | 166.61 | 0.32274 | 0.51214 | 0.50155 |
