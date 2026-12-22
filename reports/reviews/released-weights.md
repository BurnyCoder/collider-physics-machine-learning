# Reproduction from released weights

[Fixed protocol](validation-control-protocol.md) · [Code](../../scripts/audit_release.py) · [Source archives](../../results/frozen/README.md) · [All differences and boost arrays](../../results/replay/) · [Reproduction commands](../../docs/reproducibility.md#verify-the-weights-against-the-frozen-outputs)

Replayed **3 of 8** archived evaluations from pinned parameters. Of 2,421,000 validation and test predictions, 2,421,000 matched both logits exactly and 0 changed the predicted class. Maximum absolute change in class-one probability 0. These counts include the same jets across runs.

## Logit and probability differences

Each row compares a complete split. The model received no labels or row numbers. We restored the original row order before comparing. Errors are absolute. The logits column summarizes both components. P is the raw probability of class one. A sign change or probability error above 0.0001 triggers inspection, even if the average is small.

| Key | Split | Rows | Exact pairs | Mean logits | p99 logits | Max logits | Mean P | p99 P | Max P | Class changes | Flagged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [M2v3](../../results/replay/M2v3.json) | val | 403,000 | 403,000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| [M2v3](../../results/replay/M2v3.json) | test | 404,000 | 404,000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| [B2](../../results/replay/B2.json) | val | 403,000 | 403,000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| [B2](../../results/replay/B2.json) | test | 404,000 | 404,000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| [B1](../../results/replay/B1.json) | val | 403,000 | 403,000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| [B1](../../results/replay/B1.json) | test | 404,000 | 404,000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Flagged 0 outputs. Review the corresponding `inspect_rows` and saved replacements. Exact matching can verify a release against a recovered output. It cannot rule out undocumented runs, shared events or adaptive test use.

## Boosted inputs

Each γ column counts decisions that differ from the unboosted prediction on the same jet. Any flip counts distinct jets across those columns. Errors are maxima over the entire sweep. Relative logit errors can be large near a zero denominator. Invalid frames count jets with nonpositive or effectively null total four-momentum at the worst setting. Fixed references change the relation to the laboratory. Only the joint rows probe intended numerical invariance. These are deterministic prefixes, with no augmentation of the number of independent jets.

| Model | Condition | Jets | γ=1 | 1.5 | 2 | 3 | 5 | Any flip | Max relative logit error | Max abs. ΔP | Max invalid frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2v3 | Joint FP32 | 1024 | 0 | 0 | 0 | 0 | 0 | 0 | 0.1756 | 0.01185 | 0 |
| M2v3 | Fixed lab FP32 | 1024 | 0 | 35 | 46 | 74 | 118 | 166 | 419.3 | 0.9722 | 0 |
| M2v3 | Joint FP64 | 1024 | 0 | 0 | 0 | 0 | 0 | 0 | 7.777e-10 | 2.808e-11 | 0 |
| B2 | Joint FP32 | 1024 | 0 | 0 | 0 | 0 | 0 | 0 | 12.16 | 0.1008 | 0 |
| B2 | Fixed lab FP32 | 1024 | 0 | 38 | 53 | 95 | 173 | 228 | 1769 | 0.9934 | 0 |
| B2 | Joint FP64 | 1024 | 0 | 0 | 0 | 0 | 0 | 0 | 1.283e-07 | 1.955e-10 | 0 |
| B1 | Joint FP32 | 1024 | 0 | 0 | 0 | 0 | 0 | 0 | 0.5682 | 0.01389 | 0 |
| B1 | Fixed lab FP32 | 1024 | 0 | 41 | 59 | 96 | 188 | 243 | 978 | 0.983 | 0 |
| B1 | Joint FP64 | 1024 | 0 | 0 | 0 | 0 | 0 | 0 | 1.826e-09 | 4.598e-11 | 0 |

## Linear readouts

Recomputed 54 readouts using the same validation prefix and linear model. The largest absolute difference in test R² was 3.6637e-15. 0 ridge penalties differed. The [method limits](../standardized-methods-review.md) apply even when replay agrees. The predictions can depend on rounding in feature extraction and linear algebra.

| Key | Readout | Target | Validation n | Test n | Old α | New α | Old R² | New R² | ΔR² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2v3 | pooled | jet_mass | 10000 | 10000 | 0.1 | 0.1 | 0.978512 | 0.978512 | +2.4425e-15 |
| M2v3 | pooled | jet_pt | 10000 | 10000 | 0.31623 | 0.31623 | 0.170075 | 0.170075 | +1.1102e-16 |
| M2v3 | pooled | jet_eta | 10000 | 10000 | 0.1 | 0.1 | 0.205382 | 0.205382 | -1.1102e-16 |
| M2v3 | pooled | multiplicity | 10000 | 10000 | 0.031623 | 0.031623 | 0.944219 | 0.944219 | -3.3307e-16 |
| M2v3 | pooled | tau1 | 2000 | 2000 | 0.1 | 0.1 | 0.959681 | 0.959681 | +0 |
| M2v3 | pooled | tau2 | 2000 | 2000 | 0.31623 | 0.31623 | 0.905085 | 0.905085 | +0 |
| M2v3 | pooled | tau3 | 2000 | 2000 | 0.31623 | 0.31623 | 0.853670 | 0.853670 | +0 |
| M2v3 | pooled | tau21 | 2000 | 2000 | 1 | 1 | 0.562881 | 0.562881 | +0 |
| M2v3 | pooled | tau32 | 2000 | 2000 | 3.1623 | 3.1623 | 0.593275 | 0.593275 | +0 |
| M2v3 | scalar | jet_mass | 10000 | 10000 | 0.1 | 0.1 | 0.978512 | 0.978512 | +2.4425e-15 |
| M2v3 | scalar | jet_pt | 10000 | 10000 | 0.31623 | 0.31623 | 0.170075 | 0.170075 | +1.1102e-16 |
| M2v3 | scalar | jet_eta | 10000 | 10000 | 0.1 | 0.1 | 0.205382 | 0.205382 | -1.1102e-16 |
| M2v3 | scalar | multiplicity | 10000 | 10000 | 0.031623 | 0.031623 | 0.944219 | 0.944219 | -3.3307e-16 |
| M2v3 | scalar | tau1 | 2000 | 2000 | 0.1 | 0.1 | 0.959681 | 0.959681 | +0 |
| M2v3 | scalar | tau2 | 2000 | 2000 | 0.31623 | 0.31623 | 0.905085 | 0.905085 | +0 |
| M2v3 | scalar | tau3 | 2000 | 2000 | 0.31623 | 0.31623 | 0.853670 | 0.853670 | +0 |
| M2v3 | scalar | tau21 | 2000 | 2000 | 1 | 1 | 0.562881 | 0.562881 | +0 |
| M2v3 | scalar | tau32 | 2000 | 2000 | 3.1623 | 3.1623 | 0.593275 | 0.593275 | +0 |
| B2 | pooled | jet_mass | 10000 | 10000 | 0.1 | 0.1 | 0.974996 | 0.974996 | -8.8818e-16 |
| B2 | pooled | jet_pt | 10000 | 10000 | 1 | 1 | 0.152940 | 0.152940 | -2.2204e-16 |
| B2 | pooled | jet_eta | 10000 | 10000 | 0.31623 | 0.31623 | 0.143839 | 0.143839 | +2.2204e-16 |
| B2 | pooled | multiplicity | 10000 | 10000 | 0.031623 | 0.031623 | 0.949325 | 0.949325 | +1.4433e-15 |
| B2 | pooled | tau1 | 2000 | 2000 | 0.1 | 0.1 | 0.960809 | 0.960809 | +0 |
| B2 | pooled | tau2 | 2000 | 2000 | 0.1 | 0.1 | 0.901391 | 0.901391 | +0 |
| B2 | pooled | tau3 | 2000 | 2000 | 0.1 | 0.1 | 0.828131 | 0.828131 | +0 |
| B2 | pooled | tau21 | 2000 | 2000 | 0.31623 | 0.31623 | 0.572461 | 0.572461 | +0 |
| B2 | pooled | tau32 | 2000 | 2000 | 1 | 1 | 0.613108 | 0.613108 | +0 |
| B2 | scalar | jet_mass | 10000 | 10000 | 0.1 | 0.1 | 0.974996 | 0.974996 | -8.8818e-16 |
| B2 | scalar | jet_pt | 10000 | 10000 | 1 | 1 | 0.152940 | 0.152940 | -2.2204e-16 |
| B2 | scalar | jet_eta | 10000 | 10000 | 0.31623 | 0.31623 | 0.143839 | 0.143839 | +2.2204e-16 |
| B2 | scalar | multiplicity | 10000 | 10000 | 0.031623 | 0.031623 | 0.949325 | 0.949325 | +1.4433e-15 |
| B2 | scalar | tau1 | 2000 | 2000 | 0.1 | 0.1 | 0.960809 | 0.960809 | +0 |
| B2 | scalar | tau2 | 2000 | 2000 | 0.1 | 0.1 | 0.901391 | 0.901391 | +0 |
| B2 | scalar | tau3 | 2000 | 2000 | 0.1 | 0.1 | 0.828131 | 0.828131 | +0 |
| B2 | scalar | tau21 | 2000 | 2000 | 0.31623 | 0.31623 | 0.572461 | 0.572461 | +0 |
| B2 | scalar | tau32 | 2000 | 2000 | 1 | 1 | 0.613108 | 0.613108 | +0 |
| B1 | pooled | jet_mass | 10000 | 10000 | 0.1 | 0.1 | 0.966910 | 0.966910 | -2.3315e-15 |
| B1 | pooled | jet_pt | 10000 | 10000 | 0.31623 | 0.31623 | 0.147400 | 0.147400 | -1.2212e-15 |
| B1 | pooled | jet_eta | 10000 | 10000 | 0.1 | 0.1 | 0.110139 | 0.110139 | +1.1102e-16 |
| B1 | pooled | multiplicity | 10000 | 10000 | 0.031623 | 0.031623 | 0.942098 | 0.942098 | +3.6637e-15 |
| B1 | pooled | tau1 | 2000 | 2000 | 0.1 | 0.1 | 0.956550 | 0.956550 | +0 |
| B1 | pooled | tau2 | 2000 | 2000 | 0.31623 | 0.31623 | 0.886345 | 0.886345 | +0 |
| B1 | pooled | tau3 | 2000 | 2000 | 0.1 | 0.1 | 0.845394 | 0.845394 | +0 |
| B1 | pooled | tau21 | 2000 | 2000 | 0.31623 | 0.31623 | 0.587733 | 0.587733 | +0 |
| B1 | pooled | tau32 | 2000 | 2000 | 0.31623 | 0.31623 | 0.618429 | 0.618429 | +0 |
| B1 | scalar | jet_mass | 10000 | 10000 | 0.1 | 0.1 | 0.966910 | 0.966910 | -2.3315e-15 |
| B1 | scalar | jet_pt | 10000 | 10000 | 0.31623 | 0.31623 | 0.147400 | 0.147400 | -1.2212e-15 |
| B1 | scalar | jet_eta | 10000 | 10000 | 0.1 | 0.1 | 0.110139 | 0.110139 | +1.1102e-16 |
| B1 | scalar | multiplicity | 10000 | 10000 | 0.031623 | 0.031623 | 0.942098 | 0.942098 | +3.6637e-15 |
| B1 | scalar | tau1 | 2000 | 2000 | 0.1 | 0.1 | 0.956550 | 0.956550 | +0 |
| B1 | scalar | tau2 | 2000 | 2000 | 0.31623 | 0.31623 | 0.886345 | 0.886345 | +0 |
| B1 | scalar | tau3 | 2000 | 2000 | 0.1 | 0.1 | 0.845394 | 0.845394 | +0 |
| B1 | scalar | tau21 | 2000 | 2000 | 0.31623 | 0.31623 | 0.587733 | 0.587733 | +0 |
| B1 | scalar | tau32 | 2000 | 2000 | 0.31623 | 0.31623 | 0.618429 | 0.618429 | +0 |

## Card examples on CPU

The first local validation jet is compared with the archived batched GPU calculation. Class one denotes top or quark. C1b has no separate weights.

| Model | Label | CPU P(1) | Max abs. ΔP |
| --- | ---: | ---: | ---: |
| M2v3 | 0 | 0.000023 | 4.255e-08 |
| B2 | 0 | 0.000033 | 8.774e-09 |
| B1 | 0 | 0.000022 | 2.71e-08 |

## Resource observations

The wall time includes data preparation, CPU inference for card examples, verification, readouts and sweeps where applicable. System memory and CPU and GPU reservation are final snapshots. Peak allocation is the PyTorch high-water mark reset for the replay. CUDA graph eligibility allows eager execution for readouts and partial batches. No cloud instance was used.

| Key | Seconds | Batch | Graphs | Peak allocated GiB | Reserved GiB | System CPU % | System RAM GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2v3 | 563.9 | 64 | True | 0.805 | 3.93 | 23.3 | 21.27 |
| B2 | 331.0 | 64 | True | 0.42 | 1.867 | 26.5 | 21.95 |
| B1 | 324.4 | 64 | True | 0.47 | 1.977 | 30.1 | 21.9 |
