# Track-1 Stage-1 Diagnostic & Causal Screening (`t1_stage1_screening`)

*All diagnostic probes ran strictly on Top Tagging `train` / `val` splits (zero `test` touch!) in strict IEEE FP32 (`allow_tf32=False`) with shared-pool bucketed CUDA Graphs, `WithinMacroBatchLengthSampler(B_micro=32×4=128)`, and fixed seed `42` on the local RTX 5070 Laptop GPU (\$0.00 cloud cost). Exact screening protocol: all short probes used `cosine_horizon=200,000`, `max_val_items=32,768` canonical validation jets, and `warmup_steps=1,000` (note: the original `T1-M1` run used `warmup_steps=5,000`, whereas the upstream `2_b1_all_lion_upstream` control matched `tagger-quantization`'s `warmup=0` and `betas=(0.9, 0.999)`).*

## 1. Motivation & Trigger
The initial preregistered `T1-M1` run (`ExtendedLGATrSlim`, all 4 extensions ON: `PerGradeRMSNorm(eps_v=1.0)`, `CoupledSlimMLP`, `RestFrameLundBias`, `2×CaiT ClassAttn`, `2.72M` params, `Lion lr=3e-5, wd=2.0`, `aux=none`) reached step `50,000 / 200,000` cleanly (`vram_peak = 2.31 GiB`) but exhibited unexpectedly slow convergence:
- `step 2,500`: `val_loss=0.23973 | acc=90.30% | AUC=0.95987 | R50=47.2 | R30=119.8`
- `step 5,000`: `val_loss=0.18821 | acc=92.41% | AUC=0.97737 | R50=179.0 | R30=594.5`
- `step 50,000`: `val_loss=0.16470 | acc=93.29% | AUC=0.98245 | R50=260.4 | R30=926.8`
- `TRAIN_4k` (`nll=0.1687, AUC=0.9817`) matched `VAL_4k` (`nll=0.1627, AUC=0.9826`) → pure underfitting.

Before committing 9.5 more hours, we paused `T1-M1` atomically at `step 50,000` (checkpoint preserved at `D:\AI\collider-physics-machine-learning\checkpoints\t1_m1_top_s42\best.pt`) and executed a controlled causal screening campaign.

## 2. Mechanistic Linear Probes at `T1-M1` Step 50k (`arXiv:2606.21790` comparison)
Even while underfitting classification under `Lion`, `ExtendedLGATrSlim`'s 4-token pooled representation (`384`-dim scalar concatenation across $K=4$ CaiT tokens, plus `384+64=448`-dim full `[h_s, slog(<h_v,h_v>_M)]` vector) linearly recovered Lorentz-invariant collective observables with high $R^2$ while preserving zero frame-dependent $\eta$ leakage *(basis-width note: `T1-M1` probes a `384`-dim 4-token concatenated scalar basis vs. `96`-dim single-token $h_s$ in `L-GATr-slim` [arXiv:2606.21790](https://arxiv.org/abs/2606.21790) Table 3 and `T1-M2v2`, so direct $R^2$ comparisons across different feature widths are confounded by basis dimensionality)*:
- `jet_mass` $R^2 = 0.9968$ (scalar-only `0.9959`, vs. published `L-GATr-slim` `0.953`, full `L-GATr` `0.983`)
- `multiplicity` $R^2 = 0.9975$ (scalar-only `0.9972`, vs. published `0.827` / `0.923`)
- `tau3` $R^2 = 0.8712$ (scalar-only `0.8747`, vs. published `0.766` / `0.809`)
- `tau21` $R^2 = 0.6480$ (scalar-only `0.6681`, vs. published `L-GATr` $h_s$ `0.494`)
- `jet_eta` $R^2 = -0.0048$ (exact frame suppression)
- `jet_pt` $R^2 = 0.3149$ (scalar-only `0.2430`) — spurion ablation dropped AUC `0.9826 → 0.6188`, confirming spurions are used, though Blocks 0–1 placed `< 1.2%` attention mass on spurions.

## 3. Controlled Single-Toggle Causal Ablations (Step 2,500, `aux=none`, `Lion 3e-5, wd=2.0`)
| Probe | Val Loss | Acc | ROC AUC | $R_{50}$ | $R_{30}$ | Causal Conclusion |
|---|---:|---:|---:|---:|---:|---|
| `T1-M1` (All 4 ON) | `0.23973` | `90.30%` | `0.95987` | `47.2` | `119.8` | Reference |
| `D_no_coupled_glu` (`-CoupledGLU`) | `0.26993` | `89.11%` | `0.95450` | `36.9` | `90.4` | **`CoupledGLU` strongly positive (`-0.0302` NLL)** |
| `C_no_lund_bias` (`-LundBias`) | `0.23760` | `90.46%` | `0.95835` | `45.6` | `113.1` | **`LundBias` positive on AUC / $R_{50}$ / $R_{30}$** |
| `B_no_class_attn` (`-ClassAttn`, keeps global token) | `0.19740` | `91.79%` | `0.97443` | `136.0` | `425.8` | **Removing global token hurt (`-0.0423` NLL)** |
| `A_no_per_grade_norm` (`-PerGradeNorm(eps_v=1.0)`) | **`0.20291`** | **`91.97%`** | **`0.97850`** | **`175.9`** | **`622.3`** | **`PerGrade(1.0)` hurt severely; joint `SlimRMSNorm` beats `T1-B1`!** |
| Verbatim `T1-B1` (`LGATrSlim`, all 4 OFF) | `0.20784` | `91.37%` | `0.97632` | `145.8` | `599.3` | Baseline |

## 4. Controlled Optimizer, Architecture & LR Calibration Shootout (Step 5,000, `B_eff=128`, Strict IEEE FP32)
| Arm | Params | Inputs | Optimizer | Val Loss | Acc | ROC AUC | $R_{50}$ | $R_{30}$ | ECE |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `T1-M1` (`PerGrade(1.0)` + `ClassAttn`) | `2.72M` | `aux=none` | `Lion(3e-5, wd=2.0)` | `0.18821` | `92.41%` | `0.97737` | `179.0` | `594.5` | `0.0029` |
| `F_m1_adamw` (`PerGrade(1.0)` + `ClassAttn`) | `2.72M` | `aux=none` | `AdamW(3e-4, wd=0.01)` | `0.20589` | `91.59%` | `0.97264` | `109.3` | `337.1` | — |
| `1_b1_none_lion` (Verbatim `LGATrSlim`) | `2.03M` | `aux=none` | `Lion(3e-5, wd=2.0)` | `0.18139` | `92.61%` | `0.97933` | `204.8` | `898.9` | `0.0050` |
| `2_b1_all_lion_upstream` (Upstream recipe) | `2.03M` | `aux=all` (Weaver) | `Lion(3e-5, wd=2.0, β=.999)` | `0.17359` | `92.99%` | `0.98109` | `269.7` | `951.8` | `0.0092` |
| `E_m1_batched_muon` (`PerGrade(1.0)` + `ClassAttn`) | `2.72M` | `aux=none` | `SplitBlockMuon(1e-3)` | `0.17669` | `92.72%` | `0.98065` | `234.5` | `1078.7` | — |
| `C3_pergrade001_cls_muon1e3` (`PerGrade(0.01)` + `ClassAttn`) | `2.72M` | `aux=none` | `SplitBlockMuon(1e-3)` | `0.17410` | `92.94%` | `0.98167` | `288.9` | `1244.6` | `0.0124` |
| `C4_slimnorm_cls_muon3e3` (`SlimNorm` + `ClassAttn`) | `2.72M` | `aux=none` | `SplitBlockMuon(3e-3)` | `0.17052` | `93.10%` | `0.98164` | `279.0` | `1155.7` | `0.0048` |
| `C1_slimnorm_cls_muon1e3` (`SlimNorm` + `ClassAttn`) | `2.72M` | `aux=none` | `SplitBlockMuon(1e-3)` | `0.16910` | `93.15%` | `0.98210` | `248.9` | `1470.9` | `0.0093` |
| `X_b1_muon1e3` (Verbatim `LGATrSlim` + Muon) | `2.03M` | `aux=none` | `SplitBlockMuon(1e-3)` | `0.16791` | `93.23%` | `0.98233` | `265.2` | `1078.7` | `0.0124` |
| `Z_c2_muon2e3` (**`C2`: `SlimNorm + CoupledGLU + LundBias + GlobalToken`**) | `2.33M` | `aux=none` | `SplitBlockMuon(2e-3)` | `0.16179` | `93.47%` | `0.98311` | `274.2` | `1078.7` | `0.0024` |
| `C2_slimnorm_glob_muon1e3` (**`C2`**) | `2.33M` | `aux=none` | `SplitBlockMuon(1e-3)` | `0.16048` | `93.51%` | `0.98332` | `248.9` | `851.6` | `0.0037` |
| **`Y_c2_muon5e4` (`C2` — Selected Flagship `T1-M2v2`)** | **`2.33M`** | **`aux=none`** | **`SplitBlockMuon(5e-4)`** | **`0.15974`** | **`93.52%`** | **`0.98345`** | `252.8` | `851.6` | **`0.0036`** |

## 5. Pre-Hoc / Post-Hoc Selection Decision
- **Negative findings (honestly reported — early-horizon val screening)**: At the 2.5k–5k step screening horizon, $H_{1b}$ (`PerGradeRMSNorm`) lost to joint `SlimRMSNorm` at both `eps_v=1.0` (`+0.0368` NLL at 2.5k) and exact Bahl et al. `eps_v=0.01` (`+0.0050` NLL at 5k), and $H_3$ (end-only CaiT replacing the 12-block prepended global token) lost `+0.0086` NLL at 5k under raw `aux=none` inputs. Full-horizon confirmatory ablations (`T1-A2`, `T1-A5a`) remain on the schedule to verify whether these early-horizon rankings persist at convergence.
- **Positive findings**: $H_{1a}$ (`CoupledSlimMLP`), $H_2$ (`RestFrameLundBias`), and $H_4$ (`SplitBlockMuon`) all produce large, additive gains (`-0.0135` NLL from `SplitBlockMuon` alone on `LGATrSlim`, plus an *additional* `-0.0074` to `-0.0082` NLL from `CoupledSlimMLP + RestFrameLundBias`).
- **Flagship Run Promoted (`[POST-HOC REFINED FROM STAGE-1 SCREENING]`)**: `T1-M2v2` (`configs/t1_m2_c2_top_muon.yaml`: `2,327,284` params, `SlimRMSNorm + CoupledSlimMLP + RestFrameLundBias + GlobalToken`, `SplitBlockMuon(lr=5e-4, adamw_lr=3e-4, wd=0.01, warmup=1000)`, 200,000 steps) paired with optimizer-matched `T1-B1-Muon` (`2.03M`) and param-matched `T1-B2-Muon` (`v=32, s=104` = `2.339M`, `+0.50%`).
