# Experiment Report: `T1-C2` (`t1_c2_top_pfn_s42`)

- **Display Name**: `T1-C2: PFN Deep Sets Baseline`
- **Pre-Hoc / Post-Hoc Tag**: `[PREREGISTERED FAST CLASSICAL BASELINE]` (`< 1 hour` controls & lower-bound batch).
- **Config**: [configs/t1_c2_top.yaml](../../../configs/t1_c2_top.yaml)
- **Single-Source Raw Results**: [results/t1_c2_top_pfn_s42.json](../../../results/t1_c2_top_pfn_s42.json)
- **Hugging Face Repo**: `BurnyCoder/collider-ml-t1-c2-top-pfn-s42`

## 1. Methodology & Setup
- **Model**: `PFNBaseline` (Particle Flow Network / Deep Sets, [Komiske, Metodiev, Thaler 2019](https://arxiv.org/abs/1810.05165)): per-particle MLP $\Phi = [100, 100, 128]$ (ReLU) + masked sum pooling + jet-level MLP $F = [100, 100, 100]$ (ReLU) on 7 detector-frame constituent kinematics $(\Delta\eta, \Delta\phi, \ln p_T, \ln E, \ln(p_T/p_{T,J}), \ln(E/E_J), \Delta R)$, **`57,130` parameters**.
- **Training**: Strict IEEE FP32, `AdamW(lr=1e-3, wd=1e-4)`, cosine annealing (`warmup=1,000`, `max_steps=30,000`, `batch_size=256` $\approx 6.34$ full Top Tagging epochs), `vram_peak = 0.10 GiB`, `16.2 min` total wall-clock (`\$0.00` cloud cost).
- **Important Training-Horizon Transparency**: Because `T1-C2` belongs to the `< 1 hour` fast classical lower-bound batch (`57k` params, `6.3` epochs), its raw performance sits below Komiske et al.'s published 100-epoch `86k`-parameter PFN (`Phi=[100,100,256]`, `Acc = 0.932, AUC = 0.9819, R50 = 247 ± 3, R30 = 888 ± 17`). We cite the published 100-epoch PFN alongside our 6.3-epoch local PFN everywhere to prevent any strawman comparison.

## 2. Official 404,000 Test Results & Physics Diagnostics
| Metric | `T1-C2` Local PFN (`57k`, 6.3 ep) | Bootstrap 95% CI (`B=2000`) | Dedup Test (`399,273` jets) | `T1-M2v2` (`2.33M`, Raw 4-Vec) |
|---|---:|---|---:|---:|
| **Accuracy** | `0.91698` (`91.70%`) | `[0.91614, 0.91781]` | `0.91699` | **`0.94197`** (`94.20%`) |
| **ROC AUC** | `0.97173` | `[0.97125, 0.97218]` | `0.97173` | **`0.98674`** |
| **$R_{50}$** | `94.8` | `[91.2, 98.7]` | `94.6` | **`487.7`** (`5.14×`) |
| **$R_{30}$** | `302.7` | `[282.5, 323.7]` | `302.3` | **`1999.1`** (`6.60×`) |
| **Test NLL (raw / val-$T$ `T=1.029`)** | `0.20410` / `0.20407` | — | `0.20411` | **`0.14699` / `0.14512`** |
| **ECE (raw / val-$T$)** | `0.00146` / **`0.00134`** | — | `0.00134` | `0.00775` / `0.00255` |
| **QCD Mass-Sculpting `DCorr`** | `0.7975 ± 0.0018` | — | — | **`0.6692 ± 0.0026`** *(less sculpting!)* |
| **QCD `JSD` ($\varepsilon_S=0.50$)** | `0.6529` | — | — | **`0.6383`** |
| **Mass-Window `[140, 210]` GeV $R_{50}$ / $R_{30}$** | `17.8` / `54.3` | — | — | **`95.6` (`5.37×`) / `400.0` (`7.37×`)** |

- **100-dim Final-Layer Linear Probes (Ridge fitted on `val`, scored on `test`)**: `jet_mass R^2 = 0.9685`, `tau1 R^2 = 0.9706`, `multiplicity R^2 = 0.8925`, `tau2 R^2 = 0.7984`, `tau3 R^2 = 0.7276`, `tau32 R^2 = 0.4083`, `tau21 R^2 = 0.3476`, `jet_pt R^2 = 0.0708`, `jet_eta R^2 = 0.0003`.

## 3. Physics Insight
Comparing `T1-C2` (Deep Sets, sum-pooled single-particle features) against `T1-M2v2` (explicit $O(1,3)$-equivariant transformer with pairwise Lund attention bias) reveals a striking physical contrast: the non-pairwise Deep Sets model relies heavily on inclusive jet mass (`probe R^2(m_J) = 0.9685`, **`QCD DCorr = 0.7975`**) and collapses to `R50 = 17.8` inside the `[140, 210]` GeV top mass window, whereas `T1-M2v2` sculpts the QCD mass spectrum *less* (`DCorr = 0.6692`) while achieving **`5.37×` higher mass-windowed $R_{50}$ (`95.6`)** and **`7.37×` higher windowed $R_{30}$ (`400.0`)** by resolving multi-prong pairwise substructure (`tau32 R^2 = 0.5458 vs. 0.4083`).
