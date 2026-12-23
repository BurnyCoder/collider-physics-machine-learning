# Shuffled training labels · cell 6

[Original settings](../../../configs/t1_c1a_top.yaml) · [Raw record](../../../results/controls/validation_c1a_s0_p1337.json) · [Protocol](../../reviews/validation-control-protocol.md) · [All trajectories](../../reviews/validation-controls.md) · [Tensor states](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s0_p1337) · [Learnings](learnings.md)

Use the target assignment from cell 1 and change the training seed. Initialization and optimizer input order vary together.

Training seed 0, permutation seed 1337. The original C1a horizon, optimizer, cross-entropy objective and Top inputs are fixed for comparison. No hyperparameter search. The [methods](../../standardized-methods-review.md) distinguish label shuffling during fitting and evaluation. The [reproduction guide](../../../docs/reproducibility.md#reproduce-the-shuffled-training-label-diagnostic) describes the two commands.

Panel A chose step 1,000. Repeating selection after filtering A chose step 1,000. Only the original choice supplies the selected checkpoint.

| Cell | A at 0 | A at 1000 | A at 2000 | Chosen | Filtered choice | Selected B | B selected − final [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 0.302830 | 0.602347 | 0.356830 | 1000 | 1000 | 0.600950 | +0.247603 [+0.236719, +0.258210] |

| Cell | Rows | Count | Original top | Assigned top | Agreement | Pearson r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | full | 1,211,000 | 605,477 | 605,477 | 0.499736 | -0.000528 |
| 6 | consumed | 256,000 | 128,033 | 127,765 | 0.499750 | -0.000500 |

| Cell | Resumed at | Training s | Peak allocated GiB | Max sampled reserved GiB | Host RAM GiB | Mean CPU % | B peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 0 | 484.5 | 2.24 | 4.51 | 25.66 | 25.1 | 0.657 |

### Example predictions on the first panel A jets

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | 20 | 29.41 | 0.52776 | 0.49064 | 0.50059 |
| 1 | QCD | 41 | 157.05 | 0.52289 | 0.49153 | 0.49999 |
| 2 | QCD | 43 | 226.97 | 0.52293 | 0.49137 | 0.50009 |
| 3 | QCD | 71 | 96.67 | 0.52048 | 0.49156 | 0.49964 |

### Assessment outside selection

The intervals resample B jets at fixed weights and selection. Label permutations hold the scores fixed. ρ denotes Spearman correlation. All examples use the first eligible rows in order.

| Cell | Step | B AUC [95% CI] | Permuted labels, mean [central 95%] | NLL [95% CI] | NLL − ln 2 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 0 | 0.304111 [0.298171, 0.309908] | 0.49991 [0.49354, 0.50630] | 0.695378 [0.695325, 0.695430] | +0.002231 | 0.251113 |
| 6 | 1000 | 0.600950 [0.594731, 0.607127] | 0.50006 [0.49373, 0.50627] | 0.693339 [0.693329, 0.693348] | +0.000191 | 0.250096 |
| 6 | 2000 | 0.353346 [0.347300, 0.359528] | 0.49993 [0.49370, 0.50617] | 0.693470 [0.693457, 0.693482] | +0.000323 | 0.250161 |

| Cell | Step | B accuracy [95% CI] | Fraction called top | SD log odds | ρ mass | ρ initialization |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 0 | 0.507062 [0.507062, 0.507062] | 1.0000 | 0.009717 | -0.6051 | +1.0000 |
| 6 | 1000 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.001829 | +0.2930 | -0.7298 |
| 6 | 2000 | 0.387625 [0.382343, 0.393001] | 0.4778 | 0.002347 | -0.4745 | +0.8478 |

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32000 | Top | 46 | 182.95 | 0.52184 | 0.49148 | 0.50013 |
| 32001 | Top | 62 | 190.42 | 0.52100 | 0.49152 | 0.49971 |
| 32002 | Top | 41 | 166.20 | 0.52300 | 0.49133 | 0.49984 |
| 32003 | Top | 30 | 166.61 | 0.52410 | 0.49127 | 0.50044 |
