# Shuffled training labels · cell 8

[Original settings](../../../configs/t1_c1a_top.yaml) · [Raw record](../../../results/controls/validation_c1a_s2_p1337.json) · [Protocol](../../reviews/validation-control-protocol.md) · [All trajectories](../../reviews/validation-controls.md) · [Tensor states](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s2_p1337) · [Learnings](learnings.md)

Use the target assignment from cell 1 and change the training seed. Initialization and optimizer input order vary together.

Training seed 2, permutation seed 1337. The original C1a horizon, optimizer, cross-entropy objective and Top inputs are fixed for comparison. No hyperparameter search. The [methods](../../standardized-methods-review.md) distinguish label shuffling during fitting and evaluation. The [reproduction guide](../../../docs/reproducibility.md#reproduce-the-shuffled-training-label-diagnostic) describes the two commands.

Panel A chose step 1,000. Repeating selection after filtering A chose step 1,000. Only the original choice supplies the selected checkpoint.

| Cell | A at 0 | A at 1000 | A at 2000 | Chosen | Filtered choice | Selected B | B selected − final [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.704411 | 0.612332 | 0.318532 | 1000 | 1000 | — | — |

| Cell | Rows | Count | Original top | Assigned top | Agreement | Pearson r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | full | 1,211,000 | 605,477 | 605,477 | 0.499736 | -0.000528 |
| 8 | consumed | 256,000 | 128,138 | 128,081 | 0.499715 | -0.000571 |

| Cell | Resumed at | Training s | Peak allocated GiB | Max sampled reserved GiB | Host RAM GiB | Mean CPU % | B peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0 | 485.9 | 2.24 | 4.51 | 24.27 | 32.7 | — |

### Example predictions on the first panel A jets

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | 20 | 29.41 | 0.47332 | 0.50454 | 0.49571 |
| 1 | QCD | 41 | 157.05 | 0.47538 | 0.50432 | 0.49536 |
| 2 | QCD | 43 | 226.97 | 0.47568 | 0.50484 | 0.49536 |
| 3 | QCD | 71 | 96.67 | 0.47671 | 0.50465 | 0.49523 |
