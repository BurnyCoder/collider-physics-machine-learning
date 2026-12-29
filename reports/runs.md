# Run matrix and resource record

**Original full-horizon queue paused; validation-only early Top factorial matrix complete (`32/32` cells, `8/8` blocks).** See [study status](progress.md#stopping-point), [early Top results](reviews/early-factorial.md), and [Review Pass 8](reviews/review-08-early-factorial.md). Historical paused checkpoints stay untouched.

<!-- BEGIN current -->
**Original study** · **8 test evaluations** (7 Top, 1 QG), **7 released checkpoints**, and **2 paused fits**. C1b reuses a model. The observed benchmark training seed is 42. No registered multi-seed test is complete. The original queue is paused.

**Full-length ablations.** The [first A3-Reg trace](../results/_partial_top.json) ends at training step 15,000. Its last logged validation was at step 10,000. The separate attempt [`t1_a3_reg_followup_s42`](../results/_partial_top_followup.json) ends at training step 3,400 with no logged validation. A1-Reg has a [protocol](reviews/full-ablation-plan.md) but no archived fit. No frozen test result exists for either ablation. The early factorial study is separate.
<!-- END current -->

This inventory covers [configuration files](../configs/). The original test records link to individual experiment reports. The [rebuild](../src/collider_ml/publication/reports.py) checks their YAML against the corresponding raw JSON. Other links document planned work, incomplete training or reused recipes. A separate [Stage 1 transcription](experiments/t1_stage1_screening/experiment.md) documents the short screens. A recipe alone proves neither execution nor feasibility.

## Fixed classifiers on validation data

<!-- BEGIN interventions -->
The [interventions](reviews/ablation-plan.md) use 13 validation passes per classifier, including the intact result, two last-block checks, all combinations of removals and three half-strength changes. [Checked](reviews/ablations.md) 52 of 52 passes. Recorded pass time 162.8 min on local hardware. No retraining or cloud billing.

## Early Top training in matched seed blocks

**Early Top training.** 32/32 fits at 2,500 updates, 8 complete seed blocks. The design varies two components during training. The endpoint is validation loss in nats per jet. Lower is better. Our coupling (−0.002928 mean, 7/8 negative among non-ties, Holm p = 0.1406) — direction unresolved. Our pair bias (+0.001666 mean, 1/8 negative among non-ties, Holm p = 0.1406) — direction unresolved, and the mean contradicts the predicted reduction. Interaction (−0.004325 mean, 8/8 negative among non-ties, Holm p = 0.02344) — negative interaction. No mean changes sign on the stricter panel. This does not establish equivalence. The sign tests address consistency across seeds on fixed data. These short fits cannot establish a gain after full training or settle the original hypotheses. Replaying 32 released Top fits reproduced both logits exactly for 1,024,000 of 1,024,000 predictions on the same 32,000 validation jets. 0 decisions changed. [All cells, protocol and limitations](reviews/early-factorial.md)

32/32 validation endpoints retained. 0 remaining. This status changes after verification. It cannot show whether a training process is active. The original queue stays paused. Completed cells took 470.4 minutes through endpoint capture. The highest recorded GPU allocation was 2.31 GiB and sampled host usage reached 18.22 GiB. Local hardware, no cloud charges. Energy was not metered. Latest cell 32. Whole GPU at 14/14 training logs had median activity 34% and maximum sampled memory use 4.47 GiB.

| Cell | Seed | CP | Enabled | Raw NLL | Accuracy | AUC | R50 | R30 | Source |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1491883002 | 11 | Both | [0.175161](experiments/top_early_1491883002_11/experiment.md) | 0.927687 | 0.980491 | 205.92 | 745.24 | [Record](../results/early_top/cell-01.json) · [Logits](../results/early_top/cell-01.npz) |
| 2 | 1491883002 | 00 | Neither | [0.175074](experiments/top_early_1491883002_00/experiment.md) | 0.928000 | 0.980504 | 190.85 | 680.43 | [Record](../results/early_top/cell-02.json) · [Logits](../results/early_top/cell-02.npz) |
| 3 | 1491883002 | 10 | Coupling only | [0.176587](experiments/top_early_1491883002_10/experiment.md) | 0.928344 | 0.979933 | 188.55 | 521.67 | [Record](../results/early_top/cell-03.json) · [Logits](../results/early_top/cell-03.npz) |
| 4 | 1491883002 | 01 | Pair bias only | [0.177830](experiments/top_early_1491883002_01/experiment.md) | 0.927906 | 0.979657 | 159.69 | 504.84 | [Record](../results/early_top/cell-04.json) · [Logits](../results/early_top/cell-04.npz) |
| 5 | 1592698377 | 00 | Neither | [0.181666](experiments/top_early_1592698377_00/experiment.md) | 0.927719 | 0.980846 | 200.64 | 680.43 | [Record](../results/early_top/cell-05.json) · [Logits](../results/early_top/cell-05.npz) |
| 6 | 1592698377 | 10 | Coupling only | [0.179425](experiments/top_early_1592698377_10/experiment.md) | 0.928250 | 0.980689 | 217.36 | 601.92 | [Record](../results/early_top/cell-06.json) · [Logits](../results/early_top/cell-06.npz) |
| 7 | 1592698377 | 01 | Pair bias only | [0.179012](experiments/top_early_1592698377_01/experiment.md) | 0.927813 | 0.980586 | 211.49 | 680.43 | [Record](../results/early_top/cell-07.json) · [Logits](../results/early_top/cell-07.npz) |
| 8 | 1592698377 | 11 | Both | [0.173259](experiments/top_early_1592698377_11/experiment.md) | 0.931844 | 0.981270 | 217.36 | 601.92 | [Record](../results/early_top/cell-08.json) · [Logits](../results/early_top/cell-08.npz) |
| 9 | 15324323 | 10 | Coupling only | [0.186511](experiments/top_early_15324323_10/experiment.md) | 0.927375 | 0.979151 | 170.11 | 447.14 | [Record](../results/early_top/cell-09.json) · [Logits](../results/early_top/cell-09.npz) |
| 10 | 15324323 | 01 | Pair bias only | [0.188807](experiments/top_early_15324323_01/experiment.md) | 0.924844 | 0.977225 | 142.27 | 411.84 | [Record](../results/early_top/cell-10.json) · [Logits](../results/early_top/cell-10.npz) |
| 11 | 15324323 | 11 | Both | [0.185734](experiments/top_early_15324323_11/experiment.md) | 0.926094 | 0.979075 | 163.02 | 521.67 | [Record](../results/early_top/cell-11.json) · [Logits](../results/early_top/cell-11.npz) |
| 12 | 15324323 | 00 | Neither | [0.182774](experiments/top_early_15324323_00/experiment.md) | 0.927031 | 0.980651 | 226.81 | 745.24 | [Record](../results/early_top/cell-12.json) · [Logits](../results/early_top/cell-12.npz) |
| 13 | 2147167773 | 01 | Pair bias only | [0.177749](experiments/top_early_2147167773_01/experiment.md) | 0.928156 | 0.979746 | 205.92 | 539.66 | [Record](../results/early_top/cell-13.json) · [Logits](../results/early_top/cell-13.npz) |
| 14 | 2147167773 | 11 | Both | [0.175214](experiments/top_early_2147167773_11/experiment.md) | 0.929531 | 0.980529 | 198.10 | 626.00 | [Record](../results/early_top/cell-14.json) · [Logits](../results/early_top/cell-14.npz) |
| 15 | 2147167773 | 00 | Neither | [0.173682](experiments/top_early_2147167773_00/experiment.md) | 0.930219 | 0.980242 | 198.10 | 601.92 | [Record](../results/early_top/cell-15.json) · [Logits](../results/early_top/cell-15.npz) |
| 16 | 2147167773 | 10 | Coupling only | [0.172432](experiments/top_early_2147167773_10/experiment.md) | 0.930656 | 0.981369 | 214.38 | 601.92 | [Record](../results/early_top/cell-16.json) · [Logits](../results/early_top/cell-16.npz) |
| 17 | 1403467358 | 11 | Both | [0.176364](experiments/top_early_1403467358_11/experiment.md) | 0.929312 | 0.981299 | 230.15 | 601.92 | [Record](../results/early_top/cell-17.json) · [Logits](../results/early_top/cell-17.npz) |
| 18 | 1403467358 | 00 | Neither | [0.178399](experiments/top_early_1403467358_00/experiment.md) | 0.927719 | 0.979634 | 211.49 | 652.08 | [Record](../results/early_top/cell-18.json) · [Logits](../results/early_top/cell-18.npz) |
| 19 | 1403467358 | 10 | Coupling only | [0.176254](experiments/top_early_1403467358_10/experiment.md) | 0.928906 | 0.981185 | 223.57 | 601.92 | [Record](../results/early_top/cell-19.json) · [Logits](../results/early_top/cell-19.npz) |
| 20 | 1403467358 | 01 | Pair bias only | [0.178686](experiments/top_early_1403467358_01/experiment.md) | 0.927656 | 0.979990 | 223.57 | 579.63 | [Record](../results/early_top/cell-20.json) · [Logits](../results/early_top/cell-20.npz) |
| 21 | 1785332468 | 00 | Neither | [0.174894](experiments/top_early_1785332468_00/experiment.md) | 0.929500 | 0.980157 | 193.21 | 504.84 | [Record](../results/early_top/cell-21.json) · [Logits](../results/early_top/cell-21.npz) |
| 22 | 1785332468 | 10 | Coupling only | [0.175624](experiments/top_early_1785332468_10/experiment.md) | 0.928969 | 0.980147 | 200.64 | 626.00 | [Record](../results/early_top/cell-22.json) · [Logits](../results/early_top/cell-22.npz) |
| 23 | 1785332468 | 01 | Pair bias only | [0.178626](experiments/top_early_1785332468_01/experiment.md) | 0.927469 | 0.980929 | 200.64 | 680.43 | [Record](../results/early_top/cell-23.json) · [Logits](../results/early_top/cell-23.npz) |
| 24 | 1785332468 | 11 | Both | [0.175290](experiments/top_early_1785332468_11/experiment.md) | 0.929500 | 0.980239 | 184.12 | 680.43 | [Record](../results/early_top/cell-24.json) · [Logits](../results/early_top/cell-24.npz) |
| 25 | 1121982622 | 10 | Coupling only | [0.171832](experiments/top_early_1121982622_10/experiment.md) | 0.930250 | 0.980774 | 217.36 | 558.93 | [Record](../results/early_top/cell-25.json) · [Logits](../results/early_top/cell-25.npz) |
| 26 | 1121982622 | 01 | Pair bias only | [0.184685](experiments/top_early_1121982622_01/experiment.md) | 0.927875 | 0.978212 | 150.48 | 422.97 | [Record](../results/early_top/cell-26.json) · [Logits](../results/early_top/cell-26.npz) |
| 27 | 1121982622 | 11 | Both | [0.174464](experiments/top_early_1121982622_11/experiment.md) | 0.929594 | 0.980220 | 208.67 | 680.43 | [Record](../results/early_top/cell-27.json) · [Logits](../results/early_top/cell-27.npz) |
| 28 | 1121982622 | 00 | Neither | [0.175360](experiments/top_early_1121982622_00/experiment.md) | 0.929094 | 0.980041 | 179.89 | 504.84 | [Record](../results/early_top/cell-28.json) · [Logits](../results/early_top/cell-28.npz) |
| 29 | 1285844343 | 01 | Pair bias only | [0.182299](experiments/top_early_1285844343_01/experiment.md) | 0.926063 | 0.979294 | 193.21 | 579.63 | [Record](../results/early_top/cell-29.json) · [Logits](../results/early_top/cell-29.npz) |
| 30 | 1285844343 | 11 | Both | [0.171490](experiments/top_early_1285844343_11/experiment.md) | 0.931187 | 0.980940 | 205.92 | 626.00 | [Record](../results/early_top/cell-30.json) · [Logits](../results/early_top/cell-30.npz) |
| 31 | 1285844343 | 00 | Neither | [0.175220](experiments/top_early_1285844343_00/experiment.md) | 0.929156 | 0.980706 | 217.36 | 626.00 | [Record](../results/early_top/cell-31.json) · [Logits](../results/early_top/cell-31.npz) |
| 32 | 1285844343 | 10 | Coupling only | [0.172281](experiments/top_early_1285844343_10/experiment.md) | 0.930688 | 0.980817 | 208.67 | 601.92 | [Record](../results/early_top/cell-32.json) · [Logits](../results/early_top/cell-32.npz) |
<!-- END interventions -->

## Configured jobs

Dropout, auxiliary AdamW settings, exact validation schedule, input caps and dataset options are in the linked YAML. AMP indicates automatic mixed precision was requested, not measured. Batch × accum. gives microbatch size and number of gradient accumulations. LR means initial target learning rate. Decay is the primary parameter group's weight decay. Selection uses validation AUC on these binary jobs.

<!-- BEGIN matrix -->
| Recipe | Evidence | Data | Model | Settings | Seed | Optimizer LR / decay | Batch × accum. | Planned steps | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [`smoke_track1`](../configs/smoke_track1.yaml) | Smoke only | synthetic_top | extended_lgatr_slim | coupling, per-grade, class attention, lund_rest, 24 scalars | 42 | lion 0.0001 / 0.1 | 16 × 2 | 4 | FP32 |
| [`t1_a1_no_coupled_glu`](../configs/t1_a1_no_coupled_glu.yaml) | Deferred | top | extended_lgatr_slim | per-grade, class attention, lund_rest, 96 scalars | 42 | lion 3e-05 / 2 | 32 × 4 | 200000 | FP32 |
| [`t1_a1_reg_no_coupled_glu`](../configs/t1_a1_reg_no_coupled_glu.yaml) | [Planned](reviews/full-ablation-plan.md) | top | extended_lgatr_slim | offsets, lund_rest, 96 scalars | 42 | muon 0.0005 / 0.15 | 32 × 4 | 100000 | FP32 |
| [`t1_a2_no_per_grade_norm`](../configs/t1_a2_no_per_grade_norm.yaml) | Deferred | top | extended_lgatr_slim | coupling, class attention, lund_rest, 96 scalars | 42 | lion 3e-05 / 2 | 32 × 4 | 200000 | FP32 |
| [`t1_a3_no_lund_bias`](../configs/t1_a3_no_lund_bias.yaml) | Deferred | top | extended_lgatr_slim | coupling, per-grade, class attention, 96 scalars | 42 | lion 3e-05 / 2 | 32 × 4 | 200000 | FP32 |
| [`t1_a3_reg_no_lund_bias`](../configs/t1_a3_reg_no_lund_bias.yaml) | [Partial log through 15,000](../results/_partial_top.json) | top | extended_lgatr_slim | coupling, 96 scalars | 42 | muon 0.0005 / 0.15 | 32 × 4 | 100000 | FP32 |
| [`t1_a4_lhc_bias`](../configs/t1_a4_lhc_bias.yaml) | Deferred | top | extended_lgatr_slim | coupling, per-grade, class attention, lhc_part, 96 scalars | 42 | lion 3e-05 / 2 | 32 × 4 | 200000 | FP32 |
| [`t1_a4_reg_lhc_bias`](../configs/t1_a4_reg_lhc_bias.yaml) | Deferred | top | extended_lgatr_slim | coupling, offsets, lhc_part, 96 scalars | 42 | muon 0.0005 / 0.15 | 32 × 4 | 100000 | FP32 |
| [`t1_a5a_no_class_attn`](../configs/t1_a5a_no_class_attn.yaml) | Deferred | top | extended_lgatr_slim | coupling, per-grade, lund_rest, 96 scalars | 42 | lion 3e-05 / 2 | 32 × 4 | 200000 | FP32 |
| [`t1_b1_top`](../configs/t1_b1_top.yaml) | Deferred | top | lgatr_slim | 96 scalars | 42 | lion 3e-05 / 2 | 32 × 4 | 200000 | FP32 |
| [`t1_b1_top_muon`](../configs/t1_b1_top_muon.yaml) | Deferred | top | lgatr_slim | 96 scalars | 42 | muon 0.0005 / 0.01 | 32 × 4 | 200000 | FP32 |
| [`t1_b1_top_muon_reg`](../configs/t1_b1_top_muon_reg.yaml) | [B1](experiments/t1_b1_top_muon_reg_s42/experiment.md) | top | lgatr_slim | 96 scalars | 42 | muon 0.0005 / 0.15 | 32 × 4 | 100000 | FP32 |
| [`t1_b2_c2_matched_muon`](../configs/t1_b2_c2_matched_muon.yaml) | Deferred | top | lgatr_slim | 104 scalars | 42 | muon 0.0005 / 0.01 | 32 × 4 | 200000 | FP32 |
| [`t1_b2_c2_matched_muon_reg`](../configs/t1_b2_c2_matched_muon_reg.yaml) | [B2](experiments/t1_b2_c2_matched_muon_reg_s42/experiment.md) | top | lgatr_slim | 104 scalars | 42 | muon 0.0005 / 0.15 | 32 × 4 | 100000 | FP32 |
| [`t1_b2_top`](../configs/t1_b2_top.yaml) | Deferred | top | lgatr_slim | 112 scalars | 42 | lion 3e-05 / 2 | 32 × 4 | 200000 | FP32 |
| [`t1_b3_top_lloca`](../configs/t1_b3_top_lloca.yaml) | Deferred | top | lloca | — | 42 | lion 3e-05 / 2 | 32 × 4 | 200000 | FP32 |
| [`t1_b4_top_part`](../configs/t1_b4_top_part.yaml) | Deferred | top | part | — | 42 | lion 3e-05 / 2 | 32 × 4 | 200000 | FP32 |
| [`t1_b5a_qg_exp`](../configs/t1_b5a_qg_exp.yaml) | B5a paused | qg_exp | lgatr_slim | 96 scalars | 42 | muon 0.0005 / 0.15 | 32 × 4 | 100000 | FP32 |
| [`t1_c1a_top`](../configs/t1_c1a_top.yaml) | [C1a](experiments/t1_c1a_top_shuffled_s42/experiment.md) | top | extended_lgatr_slim | coupling, offsets, lund_rest, 96 scalars, label shuffle | 42 | muon 0.0005 / 0.01 | 32 × 4 | 2000 | FP32 |
| [`t1_c1b_top`](../configs/t1_c1b_top.yaml) | [C1b](experiments/t1_c1b_top_featshuffle_s42/experiment.md) | top | extended_lgatr_slim | coupling, lund_rest, 96 scalars, test permutation | 42 | reuse | — | — | FP32 |
| [`t1_c2_top`](../configs/t1_c2_top.yaml) | [C2](experiments/t1_c2_top_pfn_s42/experiment.md) | top | pfn | — | 42 | adamw 0.001 / 0.0001 | 256 × 1 | 30000 | FP32 |
| [`t1_m1_top`](../configs/t1_m1_top.yaml) | M1 paused | top | extended_lgatr_slim | coupling, per-grade, class attention, lund_rest, 96 scalars | 42 | lion 3e-05 / 2 | 32 × 4 | 200000 | FP32 |
| [`t1_m2_c2_top_muon`](../configs/t1_m2_c2_top_muon.yaml) | [M2v2](experiments/t1_m2_c2_top_muon_s42/experiment.md) | top | extended_lgatr_slim | coupling, lund_rest, 96 scalars | 42 | muon 0.0005 / 0.01 | 32 × 4 | 200000 | FP32 |
| [`t1_m2_c3_top_muon_reg`](../configs/t1_m2_c3_top_muon_reg.yaml) | [M2v3](experiments/t1_m2_c3_top_muon_reg_s42/experiment.md) | top | extended_lgatr_slim | coupling, offsets, lund_rest, 96 scalars | 42 | muon 0.0005 / 0.15 | 32 × 4 | 100000 | FP32 |
| [`t1_m2_top_muon`](../configs/t1_m2_top_muon.yaml) | Deferred | top | extended_lgatr_slim | coupling, per-grade, class attention, lund_rest, 96 scalars | 42 | muon 0.001 / 0.01 | 32 × 4 | 200000 | FP32 |
| [`t1_m3_reg_top_pauc`](../configs/t1_m3_reg_top_pauc.yaml) | Deferred | top | extended_lgatr_slim | coupling, offsets, lund_rest, 96 scalars, tail loss | 42 | muon 0.0005 / 0.15 | 64 × 2 | 100000 | FP32 |
| [`t1_m3_top_pauc`](../configs/t1_m3_top_pauc.yaml) | Deferred | top | extended_lgatr_slim | coupling, per-grade, class attention, lund_rest, 96 scalars, tail loss | 42 | lion 3e-05 / 2 | 64 × 2 | 200000 | FP32 |
| [`t1_m4a_qg_exp`](../configs/t1_m4a_qg_exp.yaml) | [M4a](experiments/t1_m4a_qg_exp_muon_reg_s42/experiment.md) | qg_exp | extended_lgatr_slim | coupling, offsets, lund_rest, 96 scalars | 42 | muon 0.0005 / 0.15 | 32 × 4 | 100000 | FP32 |
| [`t2_b1_top_omni_s`](../configs/t2_b1_top_omni_s.yaml) | Deferred | top | omnilearned | — | 42 | lion 5e-05 / 0 | 32 × 4 | 60000 | AMP |
| [`t2_b1_top_omni_s_tta`](../configs/t2_b1_top_omni_s_tta.yaml) | Deferred, reuse [t2_b1_top_omni_s](../configs/t2_b1_top_omni_s.yaml) | top | omnilearned | TTA | 42 | reuse | — | — | AMP |
| [`t2_m1_top_omni_s_equiv`](../configs/t2_m1_top_omni_s_equiv.yaml) | Deferred | top | omnilearned | TTA, adapter | 42 | lion 5e-05 / 0 | 32 × 4 | 60000 | AMP |
<!-- END matrix -->

The M2v2 schedule was stopped before the configured horizon. C1a used the smooth pair implementation with lower decay and no dropout. It does not duplicate either complete main recipe. C1b used M2v2 with a permutation of test features. The PFN used a separate learning rate, optimizer and features. M4a was initialized and trained on QG with particle ID. These differences matter for [attribution](reviews/independent-review.md).

## Measured resources

<!-- BEGIN resources -->
| Fit | Best | Saved | Last log | Resumes | Hours | GPU alloc. | GPU reserved | CPU % | RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [B1](https://huggingface.co/BurnyCoder/collider-ml-t1-b1-top-muon-reg-s42) | 95,000 | 100,000 | 100,000 | — | 4.426 | 1.681 | 3.039 | 17.9 | 26.01 |
| [B2](https://huggingface.co/BurnyCoder/collider-ml-t1-b2-c2-matched-muon-reg-s42) | 100,000 | 100,000 | 100,000 | — | 4.589 | 1.733 | 3.166 | 16.6 | 27.63 |
| [C1a](https://huggingface.co/BurnyCoder/collider-ml-t1-c1a-top-shuffled-s42) | 2,000 | 2,000 | 2,000 | — | 0.132 | 2.229 | 4.531 | 14.7 | 19.68 |
| [C2](https://huggingface.co/BurnyCoder/collider-ml-t1-c2-top-pfn-s42) | 30,000 | 30,000 | 30,000 | — | 0.193 | 0.099 | 0.229 | 61.9 | 19.05 |
| [M2v2](https://huggingface.co/BurnyCoder/collider-ml-t1-m2-c2-top-muon-s42) | 75,000 | 100,000 | 100,400 | 40,000 | 6.115 | 2.246 | 4.559 | 14.6 | 20.90 |
| [M2v3](https://huggingface.co/BurnyCoder/collider-ml-t1-m2-c3-top-muon-reg-s42) | 100,000 | 100,000 | 100,000 | 80,000 | 6.573 | 2.314 | 4.621 | 23.1 | 30.85 |
| [M4a](https://huggingface.co/BurnyCoder/collider-ml-t1-m4a-qg-exp-muon-reg-s42) | 90,000 | 100,000 | 100,000 | — | 5.890 | 2.296 | 4.615 | 42.5 | 27.93 |
| M1 | 50,000 | 50,000 | 50,200 | 2,500, 10,000 | — | 3.484 | 6.982 | 44.7 | 31.14 |
| B5a | 35,000 | 40,000 | 42,600 | — | — | 1.681 | 3.041 | 50.1 | 27.83 |

[Telemetry](../results/_provenance.json) from local runs. Hours are reported elapsed training time, including validation where timed. Dashes indicate no recorded value or no restart. Memory in GiB shows peak PyTorch allocation, maximum sampled GPU reservation and maximum sampled system RAM. CPU is the mean of system samples. These are neither total GPU usage nor dedicated process CPU/RAM. C1b reused M2v2. M1 and B5a are paused. No cloud training charge was reported. The original logs lack electricity, energy, GPU utilization and total search cost measurements.
<!-- END resources -->

See the [training history](../results/_provenance.json) and [model-by-model details](experiments/experiments.md). Peak allocation covers logged process peaks, including the earlier settings of M1. A paused run's last log can be beyond the last recoverable state. Historical checkpoints lack the sampler information needed for exact mid-epoch recovery. See the [restart checks and limits](../docs/reproducibility.md#training-evaluation-and-restart) for new runs. The paused queue has no completion date.

## Post hoc training controls

These are separate validation-only trajectories. [Design, hardware and measured intervals](reviews/validation-controls.md) · [Commands](../docs/reproducibility.md#reproduce-the-shuffled-training-label-diagnostic)

<!-- BEGIN follow-up -->
Validation-only controls have 9 of 9 fits frozen and 9 assessments complete. At training seed 42, 5/5 final AUCs on B fell outside [0.49, 0.51] (range 0.4212 to 0.6489). At permutation seed 1337, 5/5 final AUCs on B fell outside [0.49, 0.51] (range 0.3166 to 0.5810). A selected the earlier state in 6/9 fits. Among these, selection raised B AUC in 6, lowered it in 0 and left it unchanged in 0. Out-of-band ranking recurred with a different shuffled target assignment and the same initialization and input order. The two groups share the first fit. The original C1a failure stands.

On the first optimizer batch, only the shuffled labels matched both logged loss and gradient norm within tolerance in 9/9 fits. Both assignments matched in 0, and the shuffled targets missed at least one tolerance in 0. Replaying the released states on A and B reproduced both logits exactly for 1,728,000 of 1,728,000 predictions with 0 class changes. Jets recur across states. This check cannot certify the targets of every update or the historical fit.

| Cell | Training seed | Permutation seed | Status | A choice | Fit s | Assessment s | Final B AUC [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1](experiments/validation_c1a_s42_p1337/experiment.md) | 42 | 1337 | Assessed | 2000 | 534.0 | 76.8 | 0.432102 [0.425744, 0.438387] |
| [2](experiments/validation_c1a_s42_p1338/experiment.md) | 42 | 1338 | Assessed | 2000 | 531.8 | 76.7 | 0.648589 [0.643193, 0.654495] |
| [3](experiments/validation_c1a_s42_p1339/experiment.md) | 42 | 1339 | Assessed | 2000 | 526.7 | 85.4 | 0.648858 [0.642870, 0.654951] |
| [4](experiments/validation_c1a_s42_p1340/experiment.md) | 42 | 1340 | Assessed | 1000 | 525.9 | 85.6 | 0.612589 [0.606109, 0.619088] |
| [5](experiments/validation_c1a_s42_p1341/experiment.md) | 42 | 1341 | Assessed | 1000 | 544.5 | 90.1 | 0.421187 [0.414973, 0.427285] |
| [6](experiments/validation_c1a_s0_p1337/experiment.md) | 0 | 1337 | Assessed | 1000 | 519.4 | 76.5 | 0.353346 [0.347300, 0.359528] |
| [7](experiments/validation_c1a_s1_p1337/experiment.md) | 1 | 1337 | Assessed | 1000 | 515.0 | 76.8 | 0.581017 [0.574480, 0.587124] |
| [8](experiments/validation_c1a_s2_p1337/experiment.md) | 2 | 1337 | Assessed | 1000 | 515.1 | 76.9 | 0.316607 [0.310785, 0.322543] |
| [9](experiments/validation_c1a_s3_p1337/experiment.md) | 3 | 1337 | Assessed | 1000 | 513.3 | 77.1 | 0.407009 [0.400872, 0.412908] |

The validation-only shuffled-label matrix is complete. No more runs are scheduled for that control.
<!-- END follow-up -->

## Planned comparisons beyond individual recipes

| Planned evidence | Status and remaining design work |
| --- | --- |
| M1 against A1, A2, A3, A4 and A5a | Early validation screens only. Requires complete matched test comparisons. |
| M2v3 against regularized A1, A3 and A4 | YAML variants exist. No complete single-factor test. Also cross the smooth floors with dropout and decay. |
| M3 and M3-Reg | Tail surrogate deferred. Freeze the negative fraction, temperature and calibration guardrails. |
| M4a/B5a and M4b/B5b | B5a paused. [JetClass validation conversion](../docs/datasets.md#jetclass-validation-data) checked against the source. Training and test conversion, split independence and scoring on a fitted tagger remain unverified. |
| A5b and A6 | Local-neighborhood variant and precision sensitivity remain proposals. |
| T1-S1 and S2 | The five-seed confirmation and additional optimizer checks lack replicated matched outcomes. Specify arms, seed pairing, sample size and multiplicity before new testing. |
| T2-B1 and M1 | Small OmniLearned fine-tuning, signs at inference, and the residual branch have partial code. Preprocessing parity needs validation. |
| T2-M2 through M4 and S1 | Medium model comparison, fusion, logistic stacking, large-model low-rank adaptation and three-seed confirmation remain deferred. Memory fit is unmeasured. |

[Original budget and grouped schedule](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05/reports/runs.md) · [Preregistration](preregistration.md) · [Plan](plan.md)

The historical 34-core and 46-total figures were planning labels. That schedule groups multiple configurations, counts tests separately in some places, and assigns twelve extra fits while naming four models with four new seeds each in the S1 description. Its denominator cannot support an exact fraction completed. The old time and memory forecasts are retained in the linked archive as estimates only. No deferred experiment is currently scheduled.


## New QG baseline and external evaluation

<!-- BEGIN qg -->
**QG follow-up** · 4/4 stages archived, 0 outstanding. [Protocol](reviews/qg-comparison-plan.md) · [Generator test](reviews/generator-plan.md) · [Evidence](reviews/qg-comparison.md). The original B5a run stays paused.

| Stage | Elapsed or estimate | Resources or constraint |
| --- | ---: | ---: |
| New slim fit on Pythia | 4.28 h | 1.68 GiB peak allocation, 3.04 GiB max sampled reservation, sampled maxima of 27.6 GiB host RAM and 71.7% host CPU. Whole GPU at 501/501 training logs had median activity 31% and maximum sampled memory use 5.18 GiB. |
| Slim on Pythia, one selected state | 3.3 min | 0.33 GiB peak allocation |
| M4a on Herwig | 1.5 min | 0.53 GiB peak allocation, 23.6 GiB host RAM |
| Slim on Herwig | 1.0 min | 0.23 GiB peak allocation, 22.6 GiB host RAM |

An app restart interrupted training before the first validation. The last logged step was 2,400 after 392.91 training seconds. Replaying from initialization matched all 9 checked fields in all 13 log entries at recorded precision. The interrupted time is additional. This is one initialization. [Interruption and replay](reviews/qg-precheckpoint.md)

Through validation at update 25,000 of 100,000 in the fresh QG baseline (prior), median whole-GPU activity was 75% at 1,989 regular samples versus 30% at 126 optimizer logs. The two schedules observe different parts of the workload. Memory is in GiB. The table gives mean GPU activity, CPU and RAM. CPU and RAM cover the model process and the whole host. GPU use includes other processes. The observation span omits startup or shutdown time outside sampling. For the Pythia assessment, direct sampling of the interpreter began partway through validation. The observation window includes bootstrap calculations. [Timing, hardware and validation scores](experiments/resource-use.md)

| Observed windows | Samples | Span (min) | GPU busy | VRAM mean / max | CPU process / host | RAM process / host |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Interrupted QG attempt · prior](../results/resources/qg-interrupted.json.gz) | 117 | 3.9 | 75.5% | 3.59 / 3.89 | 30.0% / 61.5% | 4.96 / 26.20 |
| QG training · prior [start](../results/resources/qg-start.json.gz) + [rest](../results/resources/qg-rest.json.gz) | 7,705 | 257.4 | 77.5% | 4.81 / 5.18 | 32.1% / 48.6% | 3.78 / 24.96 |
| [QG assessment · prior](../results/resources/qg-eval.json.gz) | 140 | 4.6 | 38.4% | 2.87 / 3.21 | 20.7% / 34.8% | 3.79 / 25.22 |
| [M4a transfer · ours](../results/resources/qg-m4a.json.gz) | 100 | 3.3 | 36.3% | 3.09 / 4.69 | 16.2% / 28.5% | 1.89 / 23.36 |
| [QG transfer · prior](../results/resources/qg-slim.json.gz) | 187 | 6.2 | 32.4% | 2.98 / 3.48 | 16.9% / 30.1% | 1.60 / 22.95 |
| [Early Top validation replay · all released fits](../results/resources/top-replay.json.gz) | 369 | 12.3 | 68.8% | 3.17 / 4.65 | 5.7% / 17.4% | 1.87 / 18.35 |

The stage timer for Herwig measures input loading, checks and prediction. It excludes Pythia replay and bootstrap calculations. The separate observation windows can include both. The Pythia assessment timer includes validation, test prediction and diagnostics through readout fitting. The paired analysis follows that timer. Host totals cover all processes. Local hardware, no cloud charge. Energy and monetary cost on the host were not measured.
<!-- END qg -->
