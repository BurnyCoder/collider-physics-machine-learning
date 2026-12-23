# Limits of the same-width comparison

Pythia light-quark versus gluon tagging with the same input features, widths, update budget and regularization as M4a. We chose the archived B5a recipe to control these settings before training. Starting anew avoids a mixed trajectory across implementations. Model capacity and cost can differ. The [warm-up correction](../../../docs/reproducibility.md#training-evaluation-and-restart) can change the dropout sequence even at the same seed.

On 200,000 Pythia jets, raw log loss was 0.370976 for M4a and 0.370019 for the fresh same-width slim model. M4a minus slim was +0.000957 [+0.000538, +0.001411] nats per jet. The lower observed loss for slim contradicts the directional prediction. Both endpoints favor slim. Applying the same M4a weights to 200,000 Herwig jets changed raw loss by +0.239453 [+0.234955, +0.243910] nats relative to Pythia. The lower observed loss for Pythia agrees with the directional prediction. Both endpoints favor Pythia. On Herwig, M4a minus slim was +0.006863 [+0.006260, +0.007466] nats. The change in this gap was +0.005906 [+0.005161, +0.006631] nats. Brackets show pointwise 95% resampling intervals for fixed classifiers. They exclude training and simulation uncertainty.

The original partial run showed how the validation score evolved before interruption. Substituting its best prefix would compare different training horizons. Even after matching updates, this comparison leaves different parameter counts, historical code, tuning and training randomness. Repeat with independent seeds and hold search budgets equal before attributing a difference to the design.

[Evidence](experiment.md) · [Limitations](../../reviews/qg-comparison.md) · [Paused experiment](../t1_b5a_qg_exp_muon_reg_s42/experiment.md)
