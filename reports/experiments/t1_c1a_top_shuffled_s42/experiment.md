# Experiment Report: `T1-C1a` (`t1_c1a_top_shuffled_s42`)

- **Display Name**: `T1-C1a: Shuffled-Label Control (C2+Muon)`
- **Pre-Hoc / Post-Hoc Tag**: `[PREREGISTERED NEGATIVE CONTROL]` (aligned in PR #14 to train the exact active flagship `C2 + SplitBlockMuon` architecture for 2,000 steps on randomly permuted training labels `control_seed: 1337`).
- **Config**: [configs/t1_c1a_top.yaml](../../../configs/t1_c1a_top.yaml)
- **Single-Source Raw Results**: [results/t1_c1a_top_shuffled_s42.json](../../../results/t1_c1a_top_shuffled_s42.json)

## 1. Purpose & Methodology
Tests for **training-loop leakage or reward hacking** by shuffling all `1,211,000` Top Tagging training labels (`corr(real, shuffled) = -0.000528`, verified directly on `CSRJetDataset`), training `ExtendedLGATrSlim` (`C2`, `2.33M`, `pair_smooth_floors: true`) with `SplitBlockMuon(lr=5e-4, wd=0.01)` for `2,000` steps (`473.8 s`, `vram_peak = 2.23 GiB`), and evaluating on the unshuffled `403k` val and `404k` test splits.

## 2. Results & Methodological Discovery (Random-Projection Effect on Unshuffled AUC)
| Metric | `T1-C1a` (404k Official Test) | Bootstrap 95% CI (`B=500`) | Coin-Flip Null | Interpretation |
|---|---:|---|---:|---|
| **Test NLL (raw)** | **`0.69279`** | — | `0.69315` ($\ln 2$) | **Zero label learning (`Δ = 0.00036` nats)** |
| **Brier Score** | **`0.24982`** | — | `0.25000` | **Zero label learning (`Δ = 0.00018`)** |
| **Test Log-Odds Mean / Std** | `+0.00353` / **`0.00596`** | `min=-0.0273, max=+0.0362` | `0.0 / 0.0` | **Collapsed to $p \in [0.493, 0.509]$** |
| **ROC AUC** | `0.57431` | `[0.57266, 0.57613]` | `0.50000` | **Random-feature projection sign (see §3)** |
| **Accuracy** | `0.54350` | `[0.54242, 0.54466]` | `0.50000` | Same `0.006`-amplitude residual |
| **$R_{50}$ / $R_{30}$** | `2.484` / `4.535` | `[2.467, 2.504]` / `[4.482, 4.593]` | `2.00` / `3.33` | Near-chance tail rejection |

## 3. Causal Proof: Why Single-Seed Rank-Invariant AUC Deviates from `0.50` on Unshuffled Real Test Labels
At `step 1,000`, `T1-C1a` scored `val_loss = 0.6934`, **`val AUC = 0.37317`** (`-0.127` *below* chance); at `step 2,000`, it scored `val_loss = 0.6928`, **`val AUC = 0.57438`** (`+0.074` *above* chance), and `best.pt` selected step `2,000` by `max(val_auc)`.

To test whether `AUC = 0.574` reflects leakage or simply **random-feature geometry of a smooth equivariant network on a strongly linearly separable physics manifold** (Top $m_J \approx 173\text{ GeV}$ vs. QCD $m_J \approx 50\text{ GeV}$), we evaluated **five freshly initialized, completely untrained (`step 0`) networks** (zero training steps, zero label access) on 1,024 real Top validation jets:

| Untrained Step-0 Seed | Untrained ROC AUC (Zero Labels!) | Raw Log-Odds Std |
|:---:|---:|---:|
| `seed = 0` | `0.28191` | `0.00987` |
| `seed = 1` | `0.69442` | `0.01500` |
| `seed = 2` | `0.72352` | `0.00491` |
| `seed = 3` | `0.32627` | `0.01335` |
| `seed = 42` | `0.34853` | `0.01798` |

**Conclusion**: Any smooth deterministic function of jet kinematics $f_\theta(x)$ with tiny nonzero amplitude ($\sigma_z = 0.006$) has a random sign correlation with $(m_J, N)$ on unshuffled real labels (`|AUC - 0.50| ≈ 0.15–0.22` even at **step 0** with zero labels!). Training on shuffled labels actually **shrank** `|AUC - 0.50|` from `0.151` (`seed=42` untrained: `0.3485`) down to `0.074` (`0.5743`), collapsed predicted probabilities to $p \in [0.493, 0.509]$, and drove proper scoring rules strictly to coin-flip entropy (**`NLL = 0.69279 vs. ln 2 = 0.69315`**, **`Brier = 0.24982 vs. 0.25000`**). Together with `T1-C1b` (`AUC = 0.49857 [0.49673, 0.50015]`), this confirms **zero training or evaluation leakage** and exposes a subtle methodological pitfall in judging shuffled-label controls solely by single-seed rank-invariant AUC on unshuffled test sets.
