# Shuffled training labels · cell 5

[Original settings](../../../configs/t1_c1a_top.yaml) · [Raw record](../../../results/controls/validation_c1a_s42_p1341.json) · [Protocol](../../reviews/validation-control-protocol.md) · [All trajectories](../../reviews/validation-controls.md) · [Tensor states](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s42_p1341) · [Learnings](learnings.md)

Change the shuffled training targets alone relative to cell 1. Check that the initial weights and consumed input order match.

Training seed 42, permutation seed 1341. The original C1a horizon, optimizer, cross-entropy objective and Top inputs are fixed for comparison. No hyperparameter search. The [methods](../../standardized-methods-review.md) distinguish label shuffling during fitting and evaluation. The [reproduction guide](../../../docs/reproducibility.md#reproduce-the-shuffled-training-label-diagnostic) describes the two commands.

Panel A chose step 1,000. Repeating selection after filtering A chose step 1,000. Only the original choice supplies the selected checkpoint.

| Cell | A at 0 | A at 1000 | A at 2000 | Chosen | Filtered choice | Selected B | B selected − final [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.363631 | 0.698979 | 0.424863 | 1000 | 1000 | — | — |

| Cell | Rows | Count | Original top | Assigned top | Agreement | Pearson r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | full | 1,211,000 | 605,477 | 605,477 | 0.499557 | -0.000885 |
| 5 | consumed | 256,000 | 128,078 | 128,153 | 0.499355 | -0.001290 |

| Cell | Resumed at | Training s | Peak allocated GiB | Max sampled reserved GiB | Host RAM GiB | Mean CPU % | B peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0 | 491.9 | 2.24 | 4.51 | 23.37 | 24.7 | — |

### Example predictions on the first panel A jets

| Validation row | True label | Particles | Mass (GeV) | P(top) at 0 | P(top) at 1000 | P(top) at 2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | QCD | 20 | 29.41 | 0.32563 | 0.48967 | 0.50168 |
| 1 | QCD | 41 | 157.05 | 0.32010 | 0.48975 | 0.50171 |
| 2 | QCD | 43 | 226.97 | 0.32089 | 0.49044 | 0.50165 |
| 3 | QCD | 71 | 96.67 | 0.31758 | 0.49154 | 0.50171 |
