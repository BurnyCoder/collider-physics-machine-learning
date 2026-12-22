# Experiment Learnings: `T1-M4a` (`t1_m4a_qg_exp_muon_reg_s42`)

1. **Zero-Shot Transfer of `C2 + Reg-Muon + Smooth Lund` from Heavy 3-Prong Top Decays to Light QCD Radiation**:
   - Transferring our exact Top-Tagging recipe (`lr=5e-4, wd=0.15, dropout=0.05, 100k` cosine, `pair_smooth_floors=true`, `aux=none`) to `QG_exp` (`R=0.4`, 5-class detector PID + charge, `1.6M` jets) converged smoothly with zero overfitting (`best_step=90k`), achieving **`Acc=84.30%, AUC=0.91453 [0.91331, 0.91574], R50=41.9 [40.2, 43.8], R30=105.2 [98.2, 112.2]`** — outperforming published from-scratch `ParT_exp` (`0.9121 / 41.3 / 101.2`) and reaching within `0.00167` AUC of 1B-jet pretrained 58M `OmniLearned-m` (`0.9162`) at `25×` fewer parameters.
2. **Live Confirmation of Review Pass 6 Pre-Flight Fixes**:
   - All `QG_exp` Review Pass 6 C1/M5/m4 fixes worked seamlessly on real 200k data: dataset-aware `[25, 55]` GeV core IQR window evaluated cleanly over `102,631` jets (`R50=30.2, R30=89.5`, zero NaN), strict RFC-8259 JSON validated cleanly, and vectorized `B=2000` bootstrap completed the entire 200k val + 200k test + diagnostics suite in just `4.4 minutes`!
3. **Exact $O(1,3)$ Equivariance Preserved With 6 Particle-ID Scalars**:
   - Even with 6 Lorentz-invariant detector-PID/charge scalar inputs (`in_s_channels=10`) and smooth rest-frame Lund floors, `T1-M4a` achieved **`0 / 1,024` decision flips** across $\gamma \in \{1.0, 1.5, 2.0, 3.0, 5.0\}$ on `QG_exp` jets (`Acc=0.85059`, `R50=64.0` identically across all five boosts).
4. **Next Matched Control**: Running verbatim `T1-B5a` (`L-GATr-slim 2.03M` + identical `Reg-Muon`) on `QG_exp` immediately to run `scripts/compute_paired_bootstraps.py` (`t1_m4a_vs_t1_b5a_qg_exp`) and measure the exact out-of-task architectural delta.
