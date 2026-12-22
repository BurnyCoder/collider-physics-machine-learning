# What cell 1 can tell us

Revisit the original seed pair under the corrected training code. The historical trajectory lacks a complete training trace.

Panel A chose step 2,000. Repeating selection after filtering A chose step 2,000. Only the original choice supplies the selected checkpoint. B AUC at the fixed endpoint was 0.432102, outside the original descriptive band. The A-selected minus fixed AUC difference on B was +0.000000. Raw log loss changed by -0.000021 nats relative to a constant half.

AUC depends on order and can change sharply even with nearly constant predictions. Use the other trajectories, the raw loss and the rank correlations to interpret it. A single cell is insufficient to explain C1a or validate the architecture. [Experiment](experiment.md) · [Original settings](../../../configs/t1_c1a_top.yaml) · [Raw record](../../../results/controls/validation_c1a_s42_p1337.json) · [Protocol](../../reviews/validation-control-protocol.md) · [All trajectories](../../reviews/validation-controls.md) · [Tensor states](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s42_p1337)
