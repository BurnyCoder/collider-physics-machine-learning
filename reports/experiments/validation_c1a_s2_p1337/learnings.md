# What cell 8 can tell us

Use the target assignment from cell 1 and change the training seed. Initialization and optimizer input order vary together.

Panel A chose step 1,000. Repeating selection after filtering A chose step 1,000. Only the original choice supplies the selected checkpoint. B AUC at the fixed endpoint was 0.316607, outside the original descriptive band. The A-selected minus fixed AUC difference on B was +0.291353. Raw log loss changed by +0.000324 nats relative to a constant half.

AUC depends on order and can change sharply even with nearly constant predictions. Use the other trajectories, the raw loss and the rank correlations to interpret it. A single cell is insufficient to explain C1a or validate the architecture. [Experiment](experiment.md) · [Original settings](../../../configs/t1_c1a_top.yaml) · [Raw record](../../../results/controls/validation_c1a_s2_p1337.json) · [Protocol](../../reviews/validation-control-protocol.md) · [All trajectories](../../reviews/validation-controls.md) · [Tensor states](https://huggingface.co/BurnyCoder/collider-ml-validation-controls/tree/main/validation_c1a_s2_p1337)
