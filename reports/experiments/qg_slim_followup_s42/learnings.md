# Limits of the same-width comparison

Pythia light-quark versus gluon tagging with the same input features, widths, update budget and regularization as M4a. We chose the archived B5a recipe to control these settings before training. Starting anew avoids a mixed trajectory across implementations. Model capacity and cost can differ. The [warm-up correction](../../../docs/reproducibility.md#training-evaluation-and-restart) can change the dropout sequence even at the same seed.

The new slim fit completed 100,000 updates. Step 95,000 had the highest validation AUC (0.913104). Frozen test assessment pending. External predictions on Herwig are pending.

The original partial run showed how the validation score evolved before interruption. Substituting its best prefix would compare different training horizons. Even after matching updates, this comparison leaves different parameter counts, historical code, tuning and training randomness. Repeat with independent seeds and hold search budgets equal before attributing a difference to the design.

[Evidence](experiment.md) · [Limitations](../../reviews/qg-comparison.md) · [Paused experiment](../t1_b5a_qg_exp_muon_reg_s42/experiment.md)
