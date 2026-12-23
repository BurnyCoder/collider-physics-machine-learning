# How to read the training records

## Did the selected checkpoints visit the same training rows equally often?

No. [Plan](training-order-plan.md) · [Epoch labels and state digests](../../results/_top_epochs.json) · [Extraction and independent loader check](../../scripts/check_epoch_history.py) · [Reconstruction](../../src/collider_ml/evaluation/legacy_exposure.py)

**Observed.** At step 80,000 M2v3 resumed inside a training pass. Neither baseline resumed. The historical loop kept the epoch number but started a new permutation. All 1,503 training and 60 validation epoch labels agree with that behavior. Continuing the unfinished iterator would disagree at 43 training observations for M2v3, first at update 85,200, and none for either baseline.

**Derived.** The sampler drew without replacement from 1,211,000 row indices. Each full pass made 9,460 updates of 128 jets and dropped 120 rows. M2v3 drew two partial permutations. Under independent uniform draws these would share 552,960 × 138,240 / 1,211,000 ≈ 63,122.4 rows on average. This expectation ignores omissions in the full passes. Different row indices can also contain [duplicate jets](../../docs/datasets.md).

**Conditional reconstruction through each selected step.** The rightmost columns count training row indices visited exactly that many times across all passes. B1 also selected an earlier checkpoint. The variation in the low tail reflects the omitted final batches.

| Fit | Selected step | Full passes | Partial rows | 9 visits | 10 visits | 11 visits | 12 visits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2v3 (ours) | 100,000 | 10 | 552,960 + 138,240 | 572 | 582,946 | 564,392 | 63,090 |
| B2 (prior, widened here) | 100,000 | 10 | 691,200 | 509 | 519,982 | 690,509 | 0 |
| B1 (prior) | 95,000 | 10 | 51,200 | 1,153 | 1,158,694 | 51,153 | 0 |

**Evidence and limits.** After seeded initialization and the documented iterator draws, the final PyTorch CPU generator states match the selected checkpoints for all three fits. Continuing the interrupted permutation fails for M2v3. Rotating every permutation by one position preserves the generator states yet changes visit counts for 24 rows (M2v3), 22 rows (B2), 22 rows (B1). No complete row trace survives. This reconstruction cannot establish exact order, reproduce the GPU dropout draws or estimate the effect on test accuracy. [The current trainer](../../docs/reproducibility.md) records iterator position.

### Did the validation advantage first appear after the restart?

No. On the first 64,000 validation jets, M2v3 already had lower loss and higher AUC than both controls immediately before the restart (†). Its R50 (389.01) beat B2 (354.04) but trailed B1 (403.97) there. Rounded observations on the same development jets are correlated. These descriptive comparisons give no counterfactual for how M2v3 would have finished uninterrupted. [All logged measures](../../results/_provenance.json)

| Update | M2v3 loss | B2 loss | B1 loss | M2v3 AUC | B2 AUC | B1 AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5,000 | 0.16582 | 0.17480 | 0.17410 | 0.982351 | 0.980849 | 0.981186 |
| 10,000 | 0.17068 | 0.16844 | 0.16881 | 0.981545 | 0.981856 | 0.982189 |
| 15,000 | 0.15923 | 0.16782 | 0.16644 | 0.983817 | 0.982145 | 0.982886 |
| 20,000 | 0.16035 | 0.16928 | 0.16322 | 0.984200 | 0.983114 | 0.982901 |
| 25,000 | 0.15728 | 0.16430 | 0.16008 | 0.984696 | 0.983233 | 0.983656 |
| 30,000 | 0.15828 | 0.16248 | 0.16109 | 0.984334 | 0.983195 | 0.983855 |
| 35,000 | 0.15393 | 0.16107 | 0.16104 | 0.984821 | 0.983378 | 0.984025 |
| 40,000 | 0.15313 | 0.16112 | 0.16035 | 0.985203 | 0.983886 | 0.983645 |
| 45,000 | 0.16078 | 0.15956 | 0.15916 | 0.984776 | 0.983841 | 0.983959 |
| 50,000 | 0.15326 | 0.15755 | 0.15931 | 0.985252 | 0.984397 | 0.983919 |
| 55,000 | 0.15466 | 0.15568 | 0.15692 | 0.985393 | 0.984523 | 0.984734 |
| 60,000 | 0.15503 | 0.15404 | 0.15529 | 0.985017 | 0.985019 | 0.984834 |
| 65,000 | 0.15112 | 0.15428 | 0.15391 | 0.985668 | 0.984929 | 0.985137 |
| 70,000 | 0.15032 | 0.15359 | 0.15317 | 0.985826 | 0.985100 | 0.985142 |
| 75,000 | 0.14989 | 0.15200 | 0.15264 | 0.985956 | 0.985414 | 0.985391 |
| 80,000 † | 0.15088 | 0.15367 | 0.15124 | 0.985901 | 0.985542 | 0.985654 |
| 85,000 | 0.15004 | 0.15047 | 0.14978 | 0.986246 | 0.985748 | 0.985825 |
| 90,000 | 0.14936 | 0.15042 | 0.15030 | 0.986247 | 0.985765 | 0.985879 |
| 95,000 | 0.14735 | 0.15067 | 0.14989 | 0.986329 | 0.985831 | 0.985937 |
| 100,000 | 0.14769 | 0.15035 | 0.15032 | 0.986337 | 0.985839 | 0.985916 |

## Learning rates

The [original logger](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/ca25ec4/src/collider_ml/training/trainer.py#L568-L583) wrote the first parameter group's learning rate after advancing the schedule. At the last step this value can be unused. Every [archived rate](../../results/_provenance.json) agrees with that convention. A rate is ambiguous if both the current and next value agree with the record at relative tolerance 1e-12. Row counts include repeated step indices.

| Historical fit | Rows | Repeated steps | Ambiguous rates | First applied¹ | First logged | Resume points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [B1](../../configs/t1_b1_top_muon_reg.yaml) | 501 | 0 | 1 | 5e-07 | 1e-06 | — |
| [B2](../../configs/t1_b2_c2_matched_muon_reg.yaml) | 501 | 0 | 1 | 5e-07 | 1e-06 | — |
| [C1a](../../configs/t1_c1a_top.yaml) | 21 | 0 | 1 | 2.5e-06 | 5e-06 | — |
| [C2](../../configs/t1_c2_top.yaml) | 121 | 0 | 1 | 1e-06 | 2e-06 | — |
| [M2v2](../../configs/t1_m2_c2_top_muon.yaml) | 528 | 25 | 1 | 5e-07 | 1e-06 | 40,000 |
| [M2v3](../../configs/t1_m2_c3_top_muon_reg.yaml) | 501 | 0 | 1 | 5e-07 | 1e-06 | 80,000 |
| [M4a](../../configs/t1_m4a_qg_exp.yaml) | 501 | 0 | 1 | 5e-07 | 1e-06 | — |
| [M1](../../configs/t1_m1_top.yaml) | 519 | 16 | 1 | 6e-09 | 1.2e-08 | 2,500, 10,000 |
| [B5a](../../configs/t1_b5a_qg_exp.yaml) | 214 | 0 | 1 | 5e-07 | 1e-06 | — |

¹ First applied is the rate implied by the configured schedule at the first logged update. The historical logs do not independently establish each update or the rates of auxiliary groups. At one-based step $s$, [LambdaLR](https://docs.pytorch.org/docs/2.11/generated/torch.optim.lr_scheduler.LambdaLR.html) uses index $s-1$ before the step and index $s$ after the [scheduler advances](https://docs.pytorch.org/docs/2.11/optim.html#how-to-adjust-learning-rate). The [closed-form reconstruction](../../src/collider_ml/evaluation/evidence.py) is [tested against PyTorch](../../tests/test_training_records.py).

The [current trainer](../../src/collider_ml/training/trainer.py) records the first group's rate at the update. That convention matches 189 log entries in [9 validation controls](validation-controls.md) and all 126 available rate entries in the [fresh QG comparison](qg-comparison.md).

## Multiple traces at one step

After a resume from step 40,000, M2v2 reached update 45,000 again. A line between the two observations would imply an update that never occurred. The [plot](../../assets/figures/training_curves.png) keeps both attempts. The earlier branch stops at a cross. Neither value counts as a second training seed.

| At the repeated update | Step | Validation loss | Accuracy | AUC | R50 | R30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First attempt | 45,000 | 0.15269 | 93.725% | 0.985628 | 443.80 | 1658.42 |
| After resume | 45,000 | 0.15057 | 93.863% | 0.985839 | 450.14 | 1969.38 |

## Does the fresh QG baseline duplicate the earlier attempt?

Through the [available fresh logs](../../results/resources/qg-progress.json), 126 training entries share their update index with paused B5a. The first 26 consecutive losses agree at recorded precision. The first different logged loss was at update 5,200. At 1 of 5 common validation updates all 6 logged statistics agree at saved precision (loss, accuracy, AUC, R50, R30, ECE). Equality of rounded values cannot establish identical weights or row order. [Side-by-side histories](../experiments/resource-use.md).

B5a and the fresh fit use the same nominal recipe and seed. The new implementation uses a [separate generator for dummy CUDA graph inputs](../../src/collider_ml/training/cuda_graphs.py) during validation. [The restart test](../../docs/reproducibility.md) shows that the historical path can change subsequent random draws. This is a plausible contributor. The missing historical per-batch states and orders prevent attributing the observed divergence to one cause. Only the new fit enters the test comparison with M4a. The pause is preserved.
