# Training-label diagnostic on validation data

[Protocol committed before the runs](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/946b0fb/reports/reviews/validation-control-protocol.md) · [Recipe](../../configs/t1_c1a_top.yaml) · [Data verification](../../scripts/verify_control_inputs.py) · [Reproduction](../../docs/reproducibility.md#reproduce-the-shuffled-training-label-diagnostic)

These are post hoc negative controls. The benchmark models, their test scores and the failed historical C1a criterion remain unchanged. No file in this directory contains test predictions or test targets.

## How to read the arrays

- [inputs.json](inputs.json) binds the ordered, unpermuted inputs and the [numerical arrays](inputs.npz). The keys `train` and `val` contain original binary targets. `val_keep` excludes rounded training matches and subsequent validation copies. `assessment` gives the original validation indices of B. A is the original validation prefix. [Fingerprint conventions](../../docs/datasets.md)
- `perm-P.npz` contains a complete permutation of the training indices from permutation seed P. `order-S.npz` records every consumed row in order for training seed S. A loss target at position i equals `train[perm[order[i]]]`. Permutation, target agreement, correlation and class balance are checked over all rows and separately over consumed rows. Every batch is checked at the trainer boundary. Up to the limits of numerical reproducibility, changing P alone holds initialization and the input stream fixed.
- Each completed fit adds `validation_c1a_sS_pP.json` with configuration, code revision, content digests, training events, hardware observations, A scores, checkpoint choice and examples. A separate assessment adds the B results to the same record. Input-order and initialization checks are repeated for each comparison. Inference snapshots contain only tensors.
- `-selection.npz` and `-assessment.npz` hold original validation `indices`, `targets` and raw `logits` with dimensions (state, row, class). State order is initialization, first validation and final validation. Class order is QCD, top. The latter file includes `mass` in GeV for the capped input. Indices always refer to the unfiltered validation split.
- `bootstrap` gives conditional stratified jet intervals. `permuted_auc` gives the central randomization range after breaking the association of the fixed scores with B labels while retaining class counts. It does not refit the network or include training variability. `selected_minus_final` pairs B jets across the two states. A zero width interval when these coincide follows by identity.

Source jet labels and derived quantities use the [Top Tagging Reference Dataset](https://zenodo.org/records/2603256) by Kasieczka, Plehn, Thompson and Russel. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The transformations, training and measurements are local to this study.



## Validation panel B restricted permutations

[Protocol](../../reports/reviews/control-ranking-plan.md) · [Analysis](../../reports/reviews/control-ranking.md) · [Code](../../scripts/audit_control_ranks.py)

[rank_inputs.json](rank_inputs.json) binds [rank_inputs.npz](rank_inputs.npz) to the archived validation panel, labels and assessment rows. It contains the ordered indices, binary targets, jet mass in GeV and capped physical multiplicity. Scores come directly from the control archives and the two archived validation predictions indicated in [ranks.json](ranks.json). Under each partition, `mean` and `sd` describe the exact distribution of pooled AUC when labels are reassigned within bins at fixed scores. `residual` subtracts this mean from observed AUC. `exchangeable_rows` counts rows in mixed bins and imposes no claim about real data exchangeability. [rank_crosscheck.tsv](rank_crosscheck.tsv) is the independent [R output](../../scripts/verify_control_ranks.R), with one row per state and partition.
