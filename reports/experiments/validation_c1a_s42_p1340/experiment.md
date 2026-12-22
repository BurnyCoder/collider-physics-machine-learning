# Shuffled training labels · cell 4

[Original settings](../../../configs/t1_c1a_top.yaml) · [Raw record](../../../results/controls/validation_c1a_s42_p1340.json) · [Protocol](../../reviews/validation-control-protocol.md) · [All trajectories](../../reviews/validation-controls.md) · [Tensor states](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s42_p1340) · [Learnings](learnings.md)

Change the shuffled training targets alone relative to cell 1. Check that the initial weights and consumed input order match.

Training seed 42, permutation seed 1340. The original C1a horizon, optimizer, cross-entropy objective and Top inputs are fixed for comparison. No hyperparameter search. The [methods](../../standardized-methods-review.md) distinguish label shuffling during fitting and evaluation. The [reproduction guide](../../../docs/reproducibility.md#reproduce-the-shuffled-training-label-diagnostic) describes the two commands.

Panel A chose step 1,000. Repeating selection after filtering A chose step 1,000. Only the original choice supplies the selected checkpoint.

| Cell | A at 0 | A at 1000 | A at 2000 | Chosen | Filtered choice | Selected B | B selected − final [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.363631 | 0.739995 | 0.609582 | 1000 | 1000 | — | — |

| Cell | Rows | Count | Original top | Assigned top | Agreement | Pearson r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | full | 1,211,000 | 605,477 | 605,477 | 0.500322 | +0.000644 |
| 4 | consumed | 256,000 | 128,078 | 128,198 | 0.500180 | +0.000358 |

| Cell | Resumed at | Training s | Peak allocated GiB | Max sampled reserved GiB | Host RAM GiB | Mean CPU % | B peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0 | 491.2 | 2.24 | 4.51 | 22.76 | 23.3 | — |

### Example predictions on the first panel A jets

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | 20 | 29.41 | 0.32563 | 0.50030 | 0.50456 |
| 1 | QCD | 41 | 157.05 | 0.32010 | 0.50054 | 0.50538 |
| 2 | QCD | 43 | 226.97 | 0.32089 | 0.50075 | 0.50513 |
| 3 | QCD | 71 | 96.67 | 0.31758 | 0.50070 | 0.50563 |
