# Experiments Summary & Living Reference

*This living document summarizes all models, architectures, objectives, datasets, and outcomes across the project. All experimental numbers are populated programmatically from `results/` once runs complete.*

## Key Terms Explained (Layman & Expert)

| Term | Layman Explanation | Expert Definition |
| :--- | :--- | :--- |
| **Hadronic Jet** | A narrow spray of dozens of subatomic particles flying in roughly the same direction after a proton collision at the LHC. | Collimated spray of stable particles clustered by a sequential recombination algorithm (e.g., anti-$k_T$ with radius $R = 0.8$ or $0.4$) from a fragmenting high-$p_T$ parton. |
| **Jet Tagging** | Teaching an AI to look at a particle spray and tell which heavy particle (like a top quark or Higgs boson) created it versus ordinary background debris (QCD). | Binary or multi-class particle-cloud classification estimating the Neyman-Pearson likelihood ratio $p(x \mid S) / p(x \mid B)$ from unordered constituent 4-momenta and detector features. |
| **Background Rejection ($R_{30}, R_{50}$)** | If we keep 30% (or 50%) of real top quarks, how many false alarms do we filter out for every 1 that slips through? Higher is dramatically better. | Inverse false-positive rate $1 / \varepsilon_B$ evaluated at fixed true-positive signal efficiency $\varepsilon_S \in \{0.30, 0.50\}$. |
| **Lorentz Equivariance** | Einstein's special relativity says physics looks the same no matter how fast an observer moves or rotates; an equivariant network obeys this law automatically. | Commutation of neural layers with the Lorentz group action $f(\rho_{\text{in}}(\Lambda)x) = \rho_{\text{out}}(\Lambda)f(x)$ for $\Lambda \in O(1,3)$ (or $\mathrm{SO}^+(1,3)$) under Minkowski metric $\eta = \operatorname{diag}(+1,-1,-1,-1)$. |
| **Spurion (Symmetry Breaking)** | Telling a relativity-aware AI which direction the LHC beam pipe points so it can account for real detector edges. | Fixed reference 4-vectors (beam axis $n_\pm = (1, 0, 0, \pm 1)$ and lab time $t = (1, 0, 0, 0)$) appended as input tokens, reducing $O(1,3)$ to physical collider symmetry $\mathrm{SO}(2)_\phi$ while preserving covariant group action. |
| **Lund Plane** | A physical map showing how wide and how energetic each particle splitting inside a jet is—revealing fingerprints of heavy particle decays ($W, t$) vs. ordinary radiation. | Phase-space coordinates $(\ln(1/\Delta_{ij}), \ln k_{T,ij})$ (plus $z_{ij}, m_{ij}^2$) characterizing pairwise QCD emissions; here evaluated in the jet rest frame via exact $O(1,3)$ invariants. |
| **Irrep-Block Step-Size Mismatch** | Inside symmetry-aware networks, vector weights are shared across 4 coordinates while scalar weights act on 1; standard optimizers accidentally step them at mismatched speeds. | Spectral-norm discrepancy $R = \max_b \|\Delta W_b\|_2 / \min_b \|\Delta W_b\|_2$ across shared channel-mixing blocks $W_v \otimes I_4$ vs. $W_s \otimes I_1$ under entrywise optimizers ([arXiv:2609.08381](https://arxiv.org/abs/2609.08381)). |
| **Mass Sculpting** | When an AI cheats by mostly looking at the jet's total mass, distorting the background spectrum and risking fake discovery bumps. | Distortion of the background jet invariant mass distribution after a tagger cut, quantified via Jensen–Shannon divergence (JSD) and Distance Correlation (DCorr). |

---

## Published Reference Landscape (Pre-Experiment Baseline Context)

| Network | Architecture Family | Training Objective | Domain / Dataset | Top Acc | Top AUC | Top $R_{50}$ | Top $R_{30}$ | Source |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `PFN` | Deep Sets (point cloud) | Cross-entropy | Top (1.2M) | 0.932 | 0.9819 | $247 \pm 3$ | $888 \pm 17$ | [1810.05165](https://arxiv.org/abs/1810.05165) |
| `ParticleNet` | Dynamic kNN Graph CNN | Cross-entropy | Top (1.2M) | 0.940 | 0.9858 | $397 \pm 7$ | $1615 \pm 93$ | [1902.08570](https://arxiv.org/abs/1902.08570) |
| `ParT` (Lion, longer) | Pairwise-Biased Transformer + CaiT | Cross-entropy | Top (1.2M) | 0.9416 | 0.9865 | $485 \pm 15$ | $1808 \pm 33$ | [2512.17011](https://arxiv.org/abs/2512.17011) |
| `MIParT` | 64-ch MIA + ParT | Cross-entropy | Top (1.2M) | 0.942 | 0.9868 | $505 \pm 8$ | $2010 \pm 97$ | [2407.08682](https://arxiv.org/abs/2407.08682) |
| `IAFormer` | Differential Pair Attention | BCE | Top (1.2M) | 0.942 | 0.9870 | $510 \pm 6$ | $2012 \pm 30$ | [2505.03258](https://arxiv.org/abs/2505.03258) |
| `LLoCa-Transformer*` | Local Frame Canonicalization | Cross-entropy | Top (1.2M) | 0.9416 | 0.9866 | $492 \pm 15$ | $2150 \pm 130$ | [2508.14898](https://arxiv.org/abs/2508.14898) |
| `L-GATr*` | 16D Clifford Algebra Transformer | BCE / CE | Top (1.2M) | 0.9423 | 0.9870 | $540 \pm 20$ | $2240 \pm 70$ | [2411.00446](https://arxiv.org/abs/2411.00446) |
| `L-GATr-slim*` | Scalar+Vector Equivariant Transformer | BCE / CE | Top (1.2M) | 0.9420 | 0.9869 | $546 \pm 7$ | $2264 \pm 93$ | [2512.17011](https://arxiv.org/abs/2512.17011) |
| `OmniLearned-s` | PET v2 (3M, 1B pretrain) | CE + Flow Matching $\to$ CE | Top f.t. | 0.944 | 0.9875 | $565 \pm 12$ | $2637 \pm 128$ | [2510.24066](https://arxiv.org/abs/2510.24066) |
| `L-GATr-slim-f.t. 48M*` | Scalar+Vector (48M, JC pretrain) | CE $\to$ CE | Top f.t. | 0.9446 | 0.9880 | $693 \pm 17$ | $3062 \pm 84$ | [2608.02735](https://arxiv.org/abs/2608.02735) |
| `OmniLearned-m` | PET v2 (58M, 1B pretrain) | CE + Flow Matching $\to$ CE | Top f.t. | 0.944 | 0.9880 | $656 \pm 12$ | $3208 \pm 176$ | [2510.24066](https://arxiv.org/abs/2510.24066) |
| `OmniLearned-l` | PET v2 (423M, 1B pretrain) | CE + Flow Matching $\to$ CE | Top f.t. | 0.944 | 0.9880 | $688 \pm 9$ | $3486 \pm 157$ | [2510.24066](https://arxiv.org/abs/2510.24066) |

---

## Executed Project Experiments

### 1. Stage-1 Diagnostic, Causal Ablation & LR Screening (`reports/experiments/t1_stage1_screening/`)
- Executed strictly on Top Tagging `train`/`val` (zero `test` access) in strict IEEE FP32 (`allow_tf32=False`) with shared-pool CUDA Graphs (`B_eff=128`, seed `42`):
  - **Negative results**: Early causal screening falsified $H_{1b}$ (`PerGradeRMSNorm` trailed joint `SlimRMSNorm` at both `eps_v=1.0` and Bahl et al. `eps_v=0.01`) and $H_3$ (removing the 12-block global token in favor of end-only CaiT `ClassAttn` degraded val NLL by `+0.0086` under raw `aux=none` inputs).
  - **Positive results**: Confirmed strong, additive gains from $H_{1a}$ (`CoupledSlimMLP`, `-0.0302` NLL at step 2.5k and linear-probe $R^2$ jumping to `m_J=0.9968`, `N=0.9975`, `tau3=0.8747`, `tau21=0.6681`), $H_2$ (`RestFrameLundBias`), and $H_4$ (shape-batched FP32 `SplitBlockMuon`, `-0.0135` NLL over `Lion` on verbatim `LGATrSlim` and `-0.0292` NLL over `AdamW`).
  - **Promoted Flagship (`T1-M2v2`, `[POST-HOC REFINED FROM STAGE-1 SCREENING]`)**: `SlimRMSNorm + CoupledSlimMLP + RestFrameLundBias + GlobalToken` (`2,327,284` params) + `SplitBlockMuon(lr=5e-4, adamw_lr=3e-4, wd=0.01)` hit **`val_loss=0.15974, acc=93.52%, AUC=0.98345, ECE=0.0036`** at step 5,000 (`0.53` epochs, pure `aux=none`), beating both 50k-step `T1-M1 (Lion)` and 5k-step upstream `aux=all` `L-GATr-slim`!

### 2. Full-Horizon Test-Evaluated Runs
*(All final test metrics below are populated strictly from single-source `results/*.json` via `scripts/regenerate_all.py`; full reports in `reports/experiments/<run_id>/`.)*

- **`T1-M2v3` (`t1_m2_c3_top_muon_reg_s42`)** — `[POST-HOC COMPOSITE REGULARIZATION REFINEMENT — NEW LOCAL RECORD]`: `ExtendedLGATrSlim` (`C2`, `2,327,284` params, `aux=none`, strict IEEE FP32, `dropout_prob=0.05`, `pair_smooth_floors=true`, `SplitBlockMuon lr=5e-4, wd=0.15, 100k` cosine, `6.57 h`, `2.31 GiB` VRAM, `best.pt` at `step 100k`):
  - **Official 404k Test**: **`Acc = 0.94295 [0.94222, 0.94366]`**, **`ROC AUC = 0.98730 [0.98704, 0.98756]`**, **`$R_{50}$ = 573.6 [516.4, 639.0]`**, **`$R_{30}$ = 2347.8 [1941.5, 2969.3]`**, val-$T$-scaled (`T=1.1268`) NLL **`0.14189`**, ECE **`0.00143`**.
  - **Paired Bootstrap vs. `T1-M2v2` (`B=2000`)**: `ΔAUC = +0.00056 [+0.00048, +0.00064]` ($P=1.000$), `ΔR50 = +84.4 [+40.3, +129.3]` ($P=1.000$), `ΔAcc = +0.00098` ($P=1.000$), `ΔR30 = +370.2 [-32.2, +823.7]` ($P=0.967$).
  - **Deduplicated 399,273 Test (`-4,727` Zenodo dups)**: **`AUC = 0.98730`, `$R_{50}$ = 575.0`, `$R_{30}$ = 2375.4`** (zero memorization).
  - **Exact $O(1,3)$ Boost Sweep ($\gamma \in \{1, 1.5, 2, 3, 5\}$)**: **0/1,024 flips** (`Acc=0.96094`, `R50=504.0` identical at every $\gamma$; `abs_prob_err_mean = 1.3e-5..1.5e-4`).
  - **Hugging Face**: https://huggingface.co/BurnyCoder/collider-ml-t1-m2-c3-top-muon-reg-s42 | **Report**: [t1_m2_c3_top_muon_reg_s42/experiment.md](t1_m2_c3_top_muon_reg_s42/experiment.md).
- **`T1-M4a` (`t1_m4a_qg_exp_muon_reg_s42`)** — `[OUT-OF-TASK GENERALIZATION — QG_exp]`: Exact `T1-M2v3` (`C2 + Smooth Lund + Reg-Muon`, `2,327,860` params, zero retuning, 5-class detector PID + charge `extra_dim=6`, $R=0.4$, `5.89 h`, `2.30 GiB` VRAM, `best_step=90k`):
  - **Official 200k `QG_exp` Test (`0` duplicates)**: **`Acc = 0.84302 [0.84153, 0.84461]`**, **`ROC AUC = 0.91453 [0.91331, 0.91574]`**, **`$R_{50}$ = 41.9 [40.2, 43.8]`**, **`$R_{30}$ = 105.2 [98.2, 112.2]`**, val-$T$-scaled (`T=1.0784`) NLL `0.37020` / ECE `0.00310`, core `[25, 55]` GeV windowed `R50=30.2 / R30=89.5`, `QCD DCorr=0.2052`, **`0 / 1,024` boost flips** ($\gamma \in [1, 5]$) — beats published from-scratch `ParT_exp` (`84.0% / 0.9121 / 41.3 / 101.2`) across all four metrics!
  - **Hugging Face**: https://huggingface.co/BurnyCoder/collider-ml-t1-m4a-qg-exp-muon-reg-s42 | **Report**: [t1_m4a_qg_exp_muon_reg_s42/experiment.md](t1_m4a_qg_exp_muon_reg_s42/experiment.md).
- **`T1-B1-Muon-Reg` (`t1_b1_top_muon_reg_s42`)** — `[MATCHED VERBATIM BASELINE]`: Unmodified upstream `lgatr.nets.slim.LGATrSlim` (`2,030,626` params, `aux=none`, strict IEEE FP32, identical `Reg-Muon lr=5e-4, wd=0.15, dropout=0.05, 100k`, `4.43 h`, `1.68 GiB` VRAM, `best.pt` at `step 95k`):
  - **Official 404k Test**: `Acc = 0.94177 [0.94105, 0.94250]`, `ROC AUC = 0.98682 [0.98655, 0.98708]`, `$R_{50}$ = 537.0 [488.9, 597.4]`, `$R_{30}$ = 2148.0 [1755.8, 2656.8]`, val-$T$-scaled (`T=1.1203`) NLL `0.14447` / ECE `0.00117`, dedup `AUC=0.98682, R50=537.8, R30=2168.9`, `0/1,024` boost flips.
  - **Paired Bootstrap (`T1-M2v3 − T1-B1-Muon-Reg`, `B=2000`)**: `ΔAUC = +0.00048 [+0.00041, +0.00055]` ($13.4\sigma, P=1.000$), `ΔAcc = +0.00118` ($5.8\sigma, P=1.000$), `ΔR50 = +35.5` (point diff `+36.6`), `ΔR30 = +229.6` (point diff `+199.8`).
  - **Hugging Face**: https://huggingface.co/BurnyCoder/collider-ml-t1-b1-top-muon-reg-s42 | **Report**: [t1_b1_top_muon_reg_s42/experiment.md](t1_b1_top_muon_reg_s42/experiment.md).
- **`T1-B2-Muon-Reg` (`t1_b2_c2_matched_muon_reg_s42`)** — `[PARAM-MATCHED CAPACITY CONTROL]`: Wider unmodified upstream `lgatr.nets.slim.LGATrSlim` (`v=32, s=104`, `2,339,042` params = `+0.51%` larger than `T1-M2v3`, identical `Reg-Muon lr=5e-4, wd=0.15, dropout=0.05, 100k`, `4.59 h`, `1.73 GiB` VRAM, `best.pt` at `step 100k`):
  - **Official 404k Test**: `Acc = 0.94168 [0.94094, 0.94239]`, `ROC AUC = 0.98672 [0.98645, 0.98698]`, `$R_{50}$ = 531.4 [480.7, 588.7]`, `$R_{30}$ = 2294.5 [1887.0, 2843.9]`, val-$T$-scaled (`T=1.1246`) NLL `0.14497` / ECE `0.00139`, dedup `AUC=0.98673, R50=533.5, R30=2320.2`, `0/1,024` boost flips (at $\gamma=5$, max prob drift `0.1008`, `8.5×` larger than `T1-M2v3`).
  - **Paired Bootstrap (`T1-M2v3 − T1-B2-Muon-Reg`, `B=2000`)**: `ΔAUC = +0.00058 [+0.00051, +0.00065]` ($15.7\sigma, P=1.000$), `ΔAcc = +0.00127` ($6.4\sigma, P=1.000$), `ΔR50 = +42.7 [0.0, +84.3]` ($2.01\sigma, P=0.9745$; point diff `+42.3`), `ΔR30 = +72.4` (point diff `+53.4`), `-0.00308` cal NLL, `+18.6%` higher windowed `[140, 210]` GeV $R_{30}$ (`474.5 vs. 400.0`).
  - **Hugging Face**: https://huggingface.co/BurnyCoder/collider-ml-t1-b2-c2-matched-muon-reg-s42 | **Report**: [t1_b2_c2_matched_muon_reg_s42/experiment.md](t1_b2_c2_matched_muon_reg_s42/experiment.md).
- **`T1-M2v2` (`t1_m2_c2_top_muon_s42`)** — `[POST-HOC REFINED FROM STAGE-1 SCREENING]`: `ExtendedLGATrSlim` (`SlimRMSNorm + CoupledSlimMLP + RestFrameLundBias + 12-block GlobalToken`, `2,327,284` params, `aux=none`, strict IEEE FP32, `SplitBlockMuon lr=5e-4, wd=0.01`, val-early-stopped at `step 100k`, `best.pt` at `step 75k`):
  - **Official 404k Test**: `Acc = 0.94197 [0.94127, 0.94271]`, `ROC AUC = 0.98674 [0.98647, 0.98702]`, `$R_{50}$ = 487.7 [445.7, 544.2]`, `$R_{30}$ = 1999.1 [1655.0, 2462.4]`, raw NLL `0.14699` / val-$T$-scaled (`T=1.1793`) NLL **`0.14512`**, val-$T$-scaled ECE **`0.00255`**.
  - **Deduplicated 399,273 Test (`-4,727` Zenodo duplicates)**: `AUC = 0.98673`, `$R_{50}$ = 485.5`, `$R_{30}$ = 1975.6` (zero duplicate memorization).
  - **Hugging Face**: https://huggingface.co/BurnyCoder/collider-ml-t1-m2-c2-top-muon-s42 | **Report**: [t1_m2_c2_top_muon_s42/experiment.md](t1_m2_c2_top_muon_s42/experiment.md).
- **`T1-C1b` (`t1_c1b_top_featshuffle_s42`)** — `[NEGATIVE CONTROL]`: Frozen `T1-M2v2` (`best.pt`) evaluated on across-jet feature-shuffled 404k test split: `Acc = 0.49889 [0.49735, 0.50035]`, `ROC AUC = 0.49857 [0.49673, 0.50015]`, `R50 = 1.992`, `R30 = 3.324`, `QCD DCorr = 0.0000` (exact random chance; zero evaluation leakage). **Report**: [t1_c1b_top_featshuffle_s42/experiment.md](t1_c1b_top_featshuffle_s42/experiment.md).
- **`T1-C1a` (`t1_c1a_top_shuffled_s42`)** — `[NEGATIVE CONTROL]`: `C2 + SplitBlockMuon` trained for 2k steps on shuffled training labels (`corr = -0.0005`): collapsed to $p \in [0.493, 0.509]$ (`logit_std = 0.00596`), raw test `NLL = 0.69279` ($\approx \ln 2 = 0.69315$), `Brier = 0.24982` ($\approx 0.25000$); rank-invariant AUC on unshuffled real labels was `0.373` (step 1k) $\to$ `0.57431` (step 2k), causally explained by untrained step-0 random-feature projections (`step-0 AUC ∈ [0.282, 0.724]` across 5 seeds). **Report**: [t1_c1a_top_shuffled_s42/experiment.md](t1_c1a_top_shuffled_s42/experiment.md).
- **`T1-C2` (`t1_c2_top_pfn_s42`)** — `[FAST CLASSICAL BASELINE]`: `PFNBaseline` Deep Sets (`57,130` params, `6.34` epochs / 30k steps at `B=256`, `16.2 min`, `0.10 GiB` VRAM): `Acc = 0.91698`, `ROC AUC = 0.97173`, `R50 = 94.8`, `R30 = 302.7`, `dedup AUC = 0.97173`, `QCD DCorr = 0.7975`, mass-windowed `[140, 210]` GeV `R50 = 17.8` / `R30 = 54.3` (explicitly contrasted against published 100-epoch `86k` PFN `0.9819 / 247 / 888` and `T1-M2v2`'s lower sculpting `DCorr = 0.6692` & `5.37×` higher windowed `R50 = 95.6`). **Report**: [t1_c2_top_pfn_s42/experiment.md](t1_c2_top_pfn_s42/experiment.md).
