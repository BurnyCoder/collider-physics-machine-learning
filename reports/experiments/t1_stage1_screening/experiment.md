# Stage 1 · Exploratory validation screens

[Transcribed rows](../../../results/_screening.json) · [Historical report](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05009f576a76329119a3a9cc2b0f3570338/reports/experiments/t1_stage1_screening/experiment.md) · [M1 telemetry](../../../results/_provenance.json) · [Design](../../preregistration.md)

These are the available early results. The labels below retain the original run shorthand. The individual screening predictions, complete configs, timing logs and uncertainty estimates are missing for most rows. Counts here describe table entries, with M1 appearing twice. They do not establish the number of independent training runs. The older report describes a short validation prefix, fixed seed, cosine training and changes in warmup between M1, the short probes and the upstream-style variant. Exact budget matching is unverified.

## Reported step 2,500 ablations

| Arm | Val loss | Acc. | AUC | R50 | R30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `T1-M1` (All 4 ON) | `0.23973` | `90.30%` | `0.95987` | `47.2` | `119.8` |
| `D_no_coupled_glu` (`-CoupledGLU`) | `0.26993` | `89.11%` | `0.95450` | `36.9` | `90.4` |
| `C_no_lund_bias` (`-LundBias`) | `0.23760` | `90.46%` | `0.95835` | `45.6` | `113.1` |
| `B_no_class_attn` (`-ClassAttn`, keeps global token) | `0.19740` | `91.79%` | `0.97443` | `136.0` | `425.8` |
| `A_no_per_grade_norm` (`-PerGradeNorm(eps_v=1.0)`) | `0.20291` | `91.97%` | `0.97850` | `175.9` | `622.3` |
| Verbatim `T1-B1` (`LGATrSlim`, all 4 OFF) | `0.20784` | `91.37%` | `0.97632` | `145.8` | `599.3` |

Removing the coupled gate worsened the early reported loss. Removing the pair bias reduced loss slightly but also lowered AUC and rejection. Removing class attention restored a global token throughout the model. That comparison changes how long the readout participates as well as how it pools.

## Reported step 5,000 comparisons

| Arm | Params | Features | Optimizer | Val loss | Acc. | AUC | R50 | R30 | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T1-M1` (`PerGrade(1.0)` + `ClassAttn`) | `2.72M` | `aux=none` | `Lion(3e-5, wd=2.0)` | `0.18821` | `92.41%` | `0.97737` | `179.0` | `594.5` | `0.0029` |
| `F_m1_adamw` (`PerGrade(1.0)` + `ClassAttn`) | `2.72M` | `aux=none` | `AdamW(3e-4, wd=0.01)` | `0.20589` | `91.59%` | `0.97264` | `109.3` | `337.1` | — |
| `1_b1_none_lion` (Verbatim `LGATrSlim`) | `2.03M` | `aux=none` | `Lion(3e-5, wd=2.0)` | `0.18139` | `92.61%` | `0.97933` | `204.8` | `898.9` | `0.0050` |
| `2_b1_all_lion_upstream` (Upstream recipe) | `2.03M` | `aux=all` (Weaver) | `Lion(3e-5, wd=2.0, β=.999)` | `0.17359` | `92.99%` | `0.98109` | `269.7` | `951.8` | `0.0092` |
| `E_m1_batched_muon` (`PerGrade(1.0)` + `ClassAttn`) | `2.72M` | `aux=none` | `SplitBlockMuon(1e-3)` | `0.17669` | `92.72%` | `0.98065` | `234.5` | `1078.7` | — |
| `C3_pergrade001_cls_muon1e3` (`PerGrade(0.01)` + `ClassAttn`) | `2.72M` | `aux=none` | `SplitBlockMuon(1e-3)` | `0.17410` | `92.94%` | `0.98167` | `288.9` | `1244.6` | `0.0124` |
| `C4_slimnorm_cls_muon3e3` (`SlimNorm` + `ClassAttn`) | `2.72M` | `aux=none` | `SplitBlockMuon(3e-3)` | `0.17052` | `93.10%` | `0.98164` | `279.0` | `1155.7` | `0.0048` |
| `C1_slimnorm_cls_muon1e3` (`SlimNorm` + `ClassAttn`) | `2.72M` | `aux=none` | `SplitBlockMuon(1e-3)` | `0.16910` | `93.15%` | `0.98210` | `248.9` | `1470.9` | `0.0093` |
| `X_b1_muon1e3` (Verbatim `LGATrSlim` + Muon) | `2.03M` | `aux=none` | `SplitBlockMuon(1e-3)` | `0.16791` | `93.23%` | `0.98233` | `265.2` | `1078.7` | `0.0124` |
| `Z_c2_muon2e3` (`C2`: `SlimNorm + CoupledGLU + LundBias + GlobalToken`) | `2.33M` | `aux=none` | `SplitBlockMuon(2e-3)` | `0.16179` | `93.47%` | `0.98311` | `274.2` | `1078.7` | `0.0024` |
| `C2_slimnorm_glob_muon1e3` (`C2`) | `2.33M` | `aux=none` | `SplitBlockMuon(1e-3)` | `0.16048` | `93.51%` | `0.98332` | `248.9` | `851.6` | `0.0037` |
| `Y_c2_muon5e4` (`C2` — Selected Flagship `T1-M2v2`) | `2.33M` | `aux=none` | `SplitBlockMuon(5e-4)` | `0.15974` | `93.52%` | `0.98345` | `252.8` | `851.6` | `0.0036` |

The lowest reported loss motivated M2v2. Rejection did not pick the same arm. Optimizer settings, warmup, symmetry references, normalization and pooling were not varied in a balanced factorial design. The evidence cannot demonstrate additive causal gains, final-horizon effects or formal falsification.

## M1 checkpoint trajectory

| Step | Val loss | Acc. | AUC | R50 | R30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2500 | 0.23973 | 0.90298 | 0.959866 | 47.17 | 119.81 |
| 5000 | 0.18821 | 0.92411 | 0.977365 | 179.03 | 594.53 |
| 7500 | 0.18446 | 0.9263 | 0.978479 | 187.56 | 643.06 |
| 10000 | 0.18513 | 0.9238 | 0.979408 | 207.3 | 685.0 |
| 12500 | 0.17622 | 0.92886 | 0.979767 | 195.71 | 594.53 |
| 15000 | 0.17753 | 0.92772 | 0.979469 | 208.68 | 750.24 |
| 17500 | 0.17551 | 0.92853 | 0.980086 | 215.82 | 851.62 |
| 20000 | 0.17537 | 0.92914 | 0.980199 | 215.82 | 768.54 |
| 22500 | 0.17044 | 0.93122 | 0.981273 | 246.17 | 787.75 |
| 25000 | 0.17684 | 0.92681 | 0.981077 | 242.38 | 768.54 |
| 27500 | 0.17281 | 0.93105 | 0.981438 | 238.71 | 787.75 |
| 30000 | 0.16985 | 0.93048 | 0.981552 | 250.08 | 750.24 |
| 32500 | 0.16895 | 0.93097 | 0.981671 | 238.71 | 750.24 |
| 35000 | 0.17066 | 0.93034 | 0.981219 | 238.71 | 716.14 |
| 37500 | 0.16702 | 0.9317 | 0.981978 | 242.38 | 875.28 |
| 40000 | 0.16573 | 0.93273 | 0.982253 | 260.41 | 875.28 |
| 42500 | 0.16704 | 0.9323 | 0.982012 | 258.28 | 700.22 |
| 45000 | 0.16806 | 0.93147 | 0.98174 | 260.41 | 984.69 |
| 47500 | 0.1656 | 0.93253 | 0.982288 | 252.08 | 1016.45 |
| 50000 | 0.16467 | 0.93294 | 0.982454 | 260.41 | 926.76 |

The [original probe notes](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/cdb1a05009f576a76329119a3a9cc2b0f3570338/reports/experiments/t1_stage1_screening/experiment.md) include a small train/validation comparison, scalar and combined readouts for mass, multiplicity, transverse momentum, pseudorapidity and subjettiness, and an intervention on the reference tokens. No features or intervention arrays for those checks accompany the table. Readout widths differed. A negative pseudorapidity R² cannot establish frame suppression. A small train/validation gap cannot prove underfitting. See the [limitations](../../reviews/independent-review.md).
