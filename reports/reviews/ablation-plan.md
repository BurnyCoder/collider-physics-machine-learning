# Do the released classifiers depend on the added components?

**22 December 2026. Post hoc implementation audit.** The classifiers, their original scores, the [overlap analysis](input-sensitivity.md), the [replayed results](released-weights.md) and the [shuffled-label assessments](validation-controls.md) are known. This protocol precedes the interventions below. It changes no hypothesis decision, fitted weight on disk, checkpoint choice or training plan. There are no new test-set results in this experiment.

## Question and experimental unit

A model can contain an extra component without using it. The [registered hypotheses](../preregistration.md) require between-training comparisons. Here the question is narrower. If we interrupt an added computation in a **fixed** model, does the predicted distribution change and does its raw log loss increase on the retained validation jets? A change demonstrates dependence under that intervention. A decrease in loss contradicts the prediction of harm for that model and sample. Small changes or changes of both signs can leave the mean nearly unchanged.

Use **all** [released networks](../../results/_provenance.json) with the two coupling directions and the rest-frame pair bias. These are M2v3 and M2v2 on Top, C1a trained on permuted labels as a diagnostic, and the separately fitted M4a on QG. Retain the C1a failure regardless of these results. The feature shuffle C1b reuses M2v2, with no change to validation. B1, B2 and PFN C2 lack these additions. Their original evaluations remain [separate training comparisons](../summary.md). Do not combine tasks, select a subset based on the effect or treat an ablated model as a trained baseline.

Use the same validation order and FP32 evaluation batches as the [release replay](../../scripts/audit_release.py). Verify all validation labels and input digests before inference, then score only rows retained by the published [validation mask](../../results/_split_audit.json). This removes training matches and later copies within validation. The validation data contributed to checkpoint selection. Their use here cannot produce an independent generalization estimate. Do not load test jets for these interventions.

## Interventions fixed in advance

Follow the masking principle in [Michel, Levy and Neubig, §§2.3–3](https://arxiv.org/pdf/1905.10650) and [code](https://github.com/pmichel31415/are-16-heads-really-better-than-1). We intervene on complete **additive contributions** in the [extended network](../../src/collider_ml/models/coupled_slim.py). This differs from masking individual attention heads. In each block multiply the following tensors by the specified factor.

| Component | Parameter | What a zero removes |
| --- | --- | --- |
| Pair bias | `attention.bias_gate` | The added pair term in each head's attention logits. Keep the attention mask and the original attention. |
| Scalar to vector | `mlp.s_to_v_gate.weight` | The scalar term before the vector gate nonlinearity. Keep the original inner product. |
| Vector to scalar | `mlp.v_to_s_out.weight` | The extra projection of the signed log of the vector inner product into the scalar update. |

The two linear projections have no additive bias. Multiply every affected tensor **from its original value**, across all blocks. Keep normalizers, readout, reference vectors, model mode and every other tensor fixed. Preserve tensor addresses for [CUDA graph replay](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs). Verify that the captured calculation reads the intervention. Check against explicit zero outputs or equivalent eager bypasses on small inputs. Check the original parameters after restoration. Never save a modified checkpoint.

1. Evaluate all eight combinations of factors zero and one, including the unmodified model. Prioritize unmodified versus each single removal. Also remove both coupling paths together, and report every other combination. Even removing all three leaves weights trained with the additions.
2. As a sensitivity check, halve each contribution separately with the others unchanged. Report these intermediate effects regardless of direction. Nonlinear hidden states need not interpolate linearly.
3. Include two separate negative controls. First zero the last block's pair gates only. Its global query has zero pair bias to every key. Subsequent operations on the global output of that block are token-wise. Second, replace only the last scalar-to-vector projection with a rectangular identity matrix. That path ends in a discarded vector output. Neither change should affect the scalar logits. Verify the edits are nontrivial. A mismatch requires investigation before interpretation.

Use the unmodified run as a positive check on the comparison pipeline. Require both logits for every original row to agree exactly with their [archived values](../../results/frozen/manifest.json) on the original device and software. Apply the same exact check to the two negative controls. Preserve and report discrepancies, including nonfinite outputs. Stop interpretation for that checkpoint on a failed check. Retain all paired outputs, input and weight identifiers and timings.

## Quantities and interpretation

Let $z_i$ be the class-one logit minus the class-zero logit and let $y_i$ be the original validation label. Use FP64 for $p_i=\operatorname{sigmoid}(z_i)$ and the uncalibrated [binary log loss](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.log_loss.html) $\ell_i=\log(1+\exp[(1-2y_i)z_i])$, evaluated stably. The primary quantity is the paired mean of $d_i=\ell_i^\text{edited}-\ell_i^\text{original}$, in nats per jet. A positive sign means the edit raised loss. Cross-check against a separate log-softmax calculation. Give the point estimate and approximate pointwise 95% normal interval with standard error
$$
\sqrt{\sum_{c=0}^1 (n_c/n)^2s_c^2(d)/n_c},
$$
where $s_c^2$ is the within-class sample variance. This is the variance of a weighted sum of separate class means under independent sampling within classes and fixed class counts. A zero estimated variance is a descriptive degeneracy. Include the same calculation for each pair of removals with the third path present, using $d_i=\ell_i^{AB}-\ell_i^A-\ell_i^B+\ell_i^0$, and for the three-way contrast $\ell_i^{ABC}-\ell_i^{AB}-\ell_i^{AC}-\ell_i^{BC}+\ell_i^A+\ell_i^B+\ell_i^C-\ell_i^0$. These measure nonadditivity **on the loss scale**.

Also give raw loss, accuracy with $z_i\geq 0$ positive, tie-aware ROC AUC, counts of changed decisions split by improvement or harm, mean and maximum absolute probability change, exact logit matches and counts with absolute probability change greater than $10^{-4}$. The threshold continues the [replay triage rule](validation-control-protocol.md). It is a reporting resolution, without a claim of physical importance. Summaries of ranks, loss and probability need not move together. See [Zhang and Nanda](https://arxiv.org/abs/2309.16042) for metric sensitivity in a different setting.

These are descriptive interventions on a deterministic function. Intervals describe jet variability conditional on coefficients, classes, sample and edit. They omit seed, tuning, selection and event-correlation uncertainty. They make no simultaneous coverage or significance claim. Zeroing paths can produce unusual internal states. Interpret large losses with that caveat, analogous to the issue studied for input feature removal by [Hase, Xie and Bansal](https://arxiv.org/abs/2106.00786). No result here establishes how a model would learn with the path absent or attributes the original between-model performance difference to one component.
