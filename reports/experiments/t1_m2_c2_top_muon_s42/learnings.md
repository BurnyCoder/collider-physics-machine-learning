# Learnings: `T1-M2v2` (`t1_m2_c2_top_muon_s42`)

1. **Multi-Epoch Regularization Scaling Law for `SplitBlockMuon` (Dimensional Analysis)**:
   - Upstream `Lion(lr=3e-5, wd=2.0)` applies per-step multiplicative decay $\eta\lambda = 6.0\times 10^{-5}$ alongside high-variance sign updates, letting `L-GATr-slim` train for 21 epochs (`200k` steps) without dropout.
   - Our first full `SplitBlockMuon(lr=5e-4, wd=0.01)` run had $\eta\lambda = 5.0\times 10^{-6}$ — **`12×` weaker per-step decay** — plus zero dropout (`dropout_prob=null`) and 3× faster optimization speed. As a result, it reached peak validation performance at Epoch 8 (`step 70k–75k`: `val_loss=0.14930`, `AUC=0.98593`, `test AUC=0.98674`, `test R50=487.7`, `test R30=1999.1`) while `lr` was still `3.5e-4` (70% of peak!), then memorized training jets (`mean_tr_loss → 0.101`, `val_loss → 0.1646`) before cosine annealing could finish.
   - **Actionable takeaway**: Matching `Lion`'s decay rate under `SplitBlockMuon(lr=5e-4)` requires **`wd ≈ 0.12–0.15`** (matching Moonlight [arXiv:2502.16982](https://arxiv.org/abs/2502.16982)'s `wd = 0.1` scaling recommendation!) plus mild `SlimDropout(0.05)` and a matched `100,000`-step (~10.5-epoch) cosine schedule — simultaneously fixing overfitting, unlocking full low-LR annealing, and halving wall-clock time per run (`11.8 h → 5.9 h`).
2. **Buffered `BytesIO + os.fsync` Atomic Checkpointing Fix (PR #12)**:
   - Direct `torch.save(payload, tmp)` onto `D:\` failed once at step 45,000 with C++ `ios_base::badbit` and previously took `55s` per save. Serializing to `io.BytesIO()` first, writing one flushed/fsync'd block with 4 retries, and calling `os.replace()` cut checkpoint time `55s → 1s` with zero subsequent errors over 60,000 steps.
3. **Zero Duplicate Memorization Verified**:
   - Co-reporting official 404k test (`AUC=0.98674, R50=487.7`) alongside strictly deduplicated `399,273` test jets (`AUC=0.98673, R50=485.5`) verified that early-stopped `best.pt` (`step 75k`) had virtually zero memorization of the `4,727` official Zenodo duplicates (`ΔAUC = +0.00001`).
4. **Val-Only Temperature Scaling Works Cleanly**:
   - Fitting a single scalar $T = 1.1793$ strictly on `val` improved held-out test NLL (`0.14699 → 0.14512`) and slashed held-out test ECE `3×` (`0.00775 → 0.00255`).
