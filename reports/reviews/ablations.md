# What changes when a component is turned off?

**Post hoc validation analysis of fixed models.** The original hypotheses require new training runs. This analysis checks a different claim about the software and the released weights. We keep the original jets, disable part of the computation and observe how the predictions change. The strongest conclusion concerns the particular edited function on the evaluated sample. No result here changes the [registered decisions](independent-review.md#3-decisions-under-the-original-hypotheses).

[Plan fixed before intervening](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/8acf1ab/reports/reviews/ablation-plan.md) · [Inference](../../scripts/audit_ablation.py) · [Interventions and estimators](../../src/collider_ml/evaluation/ablation.py) · [Independent checks](../../tests/test_fixed_ablation.py) · [Reproduce](../../docs/reproducibility.md#fixed-weight-interventions)

## What is compared?

In all blocks of each eligible [extended classifier](../../src/collider_ml/models/coupled_slim.py), we multiply a particular additive term by zero for removal or by one half for a sensitivity check. We follow the idea of [masking components during inference](https://arxiv.org/pdf/1905.10650). The following edits address different terms of the [forward calculation](../../docs/architecture.md).

- **Pair** multiplies the extra rest-frame bias in the attention logits. Disabling it leaves the original self-attention, normalization and padding mask.
- **S→V** changes the projection of scalars into the vector gate. The original vector inner product remains.
- **V→S** changes the projection of a compressed vector inner product into the scalar output. It does not remove all ways the scalars can depend on vectors.

We apply the edits to M2v3 and M2v2 on Top, to the failed C1a training-label control on Top and to the M4a fit on QG. The classifier receives no labels or row indices. We require both original logits to match on every validation row, then apply the same [exclusion mask](../../results/_split_audit.json) to each condition. This mask removes training matches and later copies within validation. Earlier selection on validation limits the analysis. There is no held-out test intervention.

## Why include last-block controls?

The classifier reads the final scalar value at the global token. In the final attention layer its query sees a row of zeros in the additive pair bias. Changing the gate on that bias can affect other queries. The subsequent operations in the last block and the output map are token-wise. They give those queries no further opportunity to influence the global token. Thus the last pair gate has no directed path to the output, even though its parameter tensor is marked trainable. This statement concerns the global-token architecture with finite values.

Likewise the final scalar-to-vector projection affects only the discarded last vector update. The vector-to-scalar term uses the original invariant inner product before the first projection is added. Replacing just the final scalar-to-vector matrix with a rectangular identity should leave the logits unchanged. We test both controls separately, require the parameter values to change and check restoration against the original state. A separate [synthetic test](../../tests/test_fixed_ablation.py) compares edited parameters to scaling the contributions at module outputs. It also checks [CUDA graph replay](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs) after capture.

## Results and limitations

<!-- BEGIN measurements -->
Validation-only interventions cover 0 of 4 eligible classifiers. Pair is the additive attention bias. S→V and V→S are the extra scalar-to-vector and vector-to-scalar projections. These changes test reliance by fitted networks. Training with the component absent could give different results.
<!-- END measurements -->

The loss is **uncalibrated** binary negative log likelihood. A positive change means that applying the edit made the average prediction worse by that many nats per retained jet. A changed class can correct or introduce a mistake. AUC measures rank order and can change even when probabilities hardly move. The [plan](ablation-plan.md) defines accuracy, the probability threshold, finite differences and conditional intervals. Each two-way contrast subtracts the two individual effects from the change after removing both paths. The three-way contrast subtracts all three individual effects and all three two-way contrasts from the change after removing all paths. These measure nonadditivity on the loss scale. They cannot uniquely identify a physical mechanism or a training interaction.

All intervals are approximate pointwise normal intervals for paired changes conditional on the fitted models and observed class counts. We estimate the variance from within-class differences. The calculation assumes independent jets within each class. Exact zero variance can result from identical outputs. It is not a confidence guarantee. These intervals omit dependence between events, model training and selection. There is no multiplicity correction or formal test here.

The intervened network can visit internal states that were unusual during fitting. See [Hase, Xie and Bansal](https://arxiv.org/abs/2106.00786) for the corresponding issue in input feature removal and [Zhang and Nanda](https://arxiv.org/abs/2309.16042) for sensitivity to the chosen metric in language models. We use these as cautions across settings. Even a very large loss increase after removal would not establish a gain from training with the component. An appropriate training comparison would refit each arm under matched budgets, preprocessing and seed replication. [Design requirements](../plan.md)
