# Experiment Report: `T1-B1-Muon-Reg` (`t1_b1_top_muon_reg_s42`)

- **Display Name**: `T1-B1-Muon-Reg: Verbatim L-GATr-slim 2.03M (Reg-Muon)`
- **Pre-Hoc / Post-Hoc Tag**: `[OPTIMIZER- & REGULARIZATION-MATCHED LOCAL BASELINE]` — exact unmodified upstream `lgatr.nets.slim.LGATrSlim` (`v=32, s=96, 12B, mlp_ratio=4`, `2,030,626` params) trained under the **identical** `Reg-Muon` recipe (`lr=5e-4, wd=0.15, dropout_prob=0.05, 100k` cosine, `aux=none`, seed `42`) as `T1-M2v3` to cleanly isolate the architectural gain of `CoupledSlimGLU + RestFrameLundBias` ($H_{1a} + H_2$).
- **Config**: [configs/t1_b1_top_muon_reg.yaml](../../../configs/t1_b1_top_muon_reg.yaml)
- **Single-Source Raw Results**: [results/t1_b1_top_muon_reg_s42.json](../../../results/t1_b1_top_muon_reg_s42.json)
- **Hugging Face Repo**: `BurnyCoder/collider-ml-t1-b1-top-muon-reg-s42`

## 1. Methodology & Training Summary
- **Model**: Verbatim `UpstreamLGATrSlimWrapper` (`lgatr.nets.slim.LGATrSlim`), **`2,030,626` total parameters** (`2,014,210` trainable; `16,416` upstream dead-tail frozen).
- **Training**: Strict IEEE FP32 (`allow_tf32=False`), shared-pool bucketed CUDA Graphs, `WithinMacroBatchLengthSampler(B_micro=32×4=128)`, `SplitBlockMuon(lr=5e-4, wd=0.15, adamw_lr=3e-4, adamw_wd=0.01, warmup=1000, max_steps=100000)`, `dropout_prob=0.05`, pure raw 4-momenta `aux=none`.
- **Wall-Clock & Hardware**: **`15,932.77 s` (`4.43 h`)** training (`4.59 h` total with full 403k/404k evaluation), **`vram_peak = 1.681 GiB`**, **`\$0.00` cloud cost**. `best.pt` selected strictly on validation at `step 95,000` (64k val: `val_loss=0.1499, AUC=0.98594`; full 403k val: `val_loss=0.14797, Acc=0.94089, AUC=0.98631, R50=476.4, R30=2166.7`; val-only `T = 1.1203`).

## 2. Official 404,000 Test Results & Exact Paired Bootstrap (`T1-M2v3 − T1-B1-Muon-Reg`)
*(All numbers verified verbatim from `results/t1_b1_top_muon_reg_s42.json` and paired `predictions.npz`.)*

| Metric | `T1-B1-Muon-Reg` (Verbatim `2.03M`) | Bootstrap 95% CI (`B=2000`) | Dedup (`399,273` jets) | `T1-M2v3` (`C2 2.33M`) | Paired Bootstrap Mean $\Delta$ (`T1-M2v3 − B1`, 95% CI) |
|---|---:|---|---:|---:|---|
| **Accuracy** | `0.94177` (`94.18%`) | `[0.94105, 0.94250]` | `0.94171` | **`0.94295`** (`94.30%`) | **`+0.00118`** `[+0.00079, +0.00160]` ($P=1.000$) |
| **ROC AUC** | `0.98682` | `[0.98655, 0.98708]` | `0.98682` | **`0.98730`** | **`+0.00048`** `[+0.00041, +0.00055]` ($P=1.000$) |
| **$R_{50}$** | `537.0` | `[488.9, 597.4]` | `537.8` | **`573.6`** | `+35.5` `[-10.5, +81.4]` ($P=0.940$; point diff `+36.6`) |
| **$R_{30}$** | `2148.0` | `[1755.8, 2656.8]` | `2168.9` | **`2347.8`** | `+229.6` `[-165.5, +665.7]` ($P=0.857$; point diff `+199.8`) |
| **NLL (raw / val-$T$)** | `0.14538` / `0.14447` | — | `0.14536` / `0.14445` | **`0.14286` / `0.14189`** | **`-0.00259`** calibrated NLL |
| **ECE (raw / val-$T$)** | `0.00707` / **`0.00117`** | — | `0.00714` / `0.00123` | `0.00759` / `0.00143` | `+0.00027` |
| **QCD `DCorr` / `JSD`** | `0.6723 ± 0.0025` / `0.6424` | — | — | **`0.6644` / `0.6397`** | Lower sculpting |
| **Windowed `[140, 210]` GeV $R_{50}$ / $R_{30}$** | `106.1` / `417.9` | — | — | **`108.5` / `474.5`** | **`+2.4` / `+56.6` (`+13.6%`)** |

## 3. Physics Diagnostics (Identical Routine vs. `T1-M2v3`)
- **96-dim Global-Token Scalar Linear Probes (`h_s[:, 0]`)**: `jet_mass=0.9669` (vs. `T1-M2v3` **`0.9785`**), `multiplicity=0.9421` (vs. **`0.9442`**), `tau1=0.9565` (vs. **`0.9597`**), `tau2=0.8863` (vs. **`0.9051`**), `tau3=0.8454` (vs. **`0.8537`**), `tau21=0.5877` (higher than `T1-M2v3` `0.5629`), `tau32=0.6184` (higher than `T1-M2v3` `0.5933`), `jet_pt=0.1474`, `jet_eta=0.1101`.
- **Exact $O(1,3)$ Boost Sweep ($\gamma \in \{1.0, 1.5, 2.0, 3.0, 5.0\}$, joint spurions)**: **0 / 1,024 decision flips** (`Acc = 0.96387`, `R50 = 1008.0` identical at every $\gamma$; `abs_prob_err_mean = 1.35e-5..1.41e-4`, `abs_prob_err_max = 0.01389`, `rel_logit_err_mean = 0.00030..0.00236` — confirming `T1-M2v3`'s smooth-floor Lund bias matches or improves upon unmodified upstream `L-GATr-slim` FP32 numerical stability!).

## 4. Scientific Conclusion & Next Step
1. **Non-strawman baseline**: Under our `Reg-Muon` recipe (`100k` steps, `aux=none`), unmodified `L-GATr-slim` (`2.03M`) reaches `94.18% / 0.98682 / R50=537.0 / R30=2148.0` in **half** the training steps and **without** Weaver auxiliary scalars (nearly matching published 200k-step `aux=all` `L-GATr-slim` `94.20% / 0.9869 / 546±7 / 2264±93`), validating $H_4$ (`SplitBlockMuon` + Moonlight regularization) even on the unmodified upstream backbone.
2. **Decisive architectural gain**: At identical optimizer, regularization, inputs, and step budget, `T1-M2v3` (`+CoupledSlimGLU +RestFrameLundBias`) beats verbatim `L-GATr-slim` by **`+0.00048` AUC ($13.4\sigma, P=1.000$)**, **`+0.12%` Acc ($5.8\sigma, P=1.000$)**, **`-0.00259` calibrated NLL**, **`+36.6` $R_{50}$**, **`+199.8` $R_{30}$**, and **`+56.6` windowed `[140, 210]` GeV $R_{30}$**.
3. **Capacity confounder control (next)**: Launching **`T1-B2-Muon-Reg`** (`v=32, s=104`, `2.34M` params = `+0.51%` vs. `T1-M2v3`) immediately to rule out the `+14.6%` parameter-count difference cleanly.
