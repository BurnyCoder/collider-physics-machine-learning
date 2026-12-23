# Shuffled training labels · cell 9

[Original settings](../../../configs/t1_c1a_top.yaml) · [Raw record](../../../results/controls/validation_c1a_s3_p1337.json) · [Protocol](../../reviews/validation-control-protocol.md) · [All trajectories](../../reviews/validation-controls.md) · [Tensor states](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s3_p1337) · [Learnings](learnings.md)

Use the target assignment from cell 1 and change the training seed. Initialization and optimizer input order vary together.

Training seed 3, permutation seed 1337. The original C1a horizon, optimizer, cross-entropy objective and Top inputs are fixed for comparison. No hyperparameter search. The [methods](../../standardized-methods-review.md) distinguish label shuffling during fitting and evaluation. The [reproduction guide](../../../docs/reproducibility.md#reproduce-the-shuffled-training-label-diagnostic) describes the two commands.

Panel A chose step 1,000. Repeating selection after filtering A chose step 1,000. Only the original choice supplies the selected checkpoint.

| Cell | A at 0 | A at 1000 | A at 2000 | Chosen | Filtered choice | Selected B | B selected − final [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 0.339312 | 0.672145 | 0.414921 | 1000 | 1000 | 0.671877 | +0.264868 [+0.254259, +0.275445] |

| Cell | Rows | Count | Original top | Assigned top | Agreement | Pearson r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | full | 1,211,000 | 605,477 | 605,477 | 0.499736 | -0.000528 |
| 9 | consumed | 256,000 | 128,012 | 127,634 | 0.500742 | +0.001485 |

| Cell | Resumed at | Training s | Peak allocated GiB | Max sampled reserved GiB | Host RAM GiB | Mean CPU % | B peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 0 | 482.0 | 2.24 | 4.51 | 24.60 | 36.4 | 0.657 |

### Example predictions on the first panel A jets

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | 20 | 29.41 | 0.42699 | 0.49204 | 0.50040 |
| 1 | QCD | 41 | 157.05 | 0.42129 | 0.49308 | 0.50022 |
| 2 | QCD | 43 | 226.97 | 0.42189 | 0.49298 | 0.50039 |
| 3 | QCD | 71 | 96.67 | 0.41826 | 0.49357 | 0.49998 |

### Assessment outside selection

The intervals resample B jets at fixed weights and selection. Label permutations hold the scores fixed. ρ denotes Spearman correlation. All examples use the first eligible rows in order.

| Cell | Step | B AUC [95% CI] | Permuted labels, mean [central 95%] | NLL [95% CI] | NLL − ln 2 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 0 | 0.336775 [0.330607, 0.342973] | 0.49992 [0.49350, 0.50620] | 0.710121 [0.710057, 0.710184] | +0.016974 | 0.258374 |
| 9 | 1000 | 0.671877 [0.665829, 0.677929] | 0.50009 [0.49372, 0.50645] | 0.693067 [0.693056, 0.693079] | -0.000080 | 0.249960 |
| 9 | 2000 | 0.407009 [0.400872, 0.412908] | 0.49999 [0.49356, 0.50659] | 0.693346 [0.693334, 0.693358] | +0.000199 | 0.250100 |

| Cell | Step | B accuracy [95% CI] | Fraction called top | SD log odds | ρ mass | ρ initialization |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 0 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.013107 | -0.5694 | +1.0000 |
| 9 | 1000 | 0.492937 [0.492937, 0.492937] | 0.0000 | 0.002219 | +0.5479 | -0.9302 |
| 9 | 2000 | 0.430969 [0.425719, 0.436251] | 0.4900 | 0.002146 | -0.3503 | +0.6968 |

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32000 | Top | 46 | 182.95 | 0.42113 | 0.49313 | 0.50054 |
| 32001 | Top | 62 | 190.42 | 0.41944 | 0.49338 | 0.50002 |
| 32002 | Top | 41 | 166.20 | 0.42148 | 0.49299 | 0.50000 |
| 32003 | Top | 30 | 166.61 | 0.42422 | 0.49268 | 0.50074 |
