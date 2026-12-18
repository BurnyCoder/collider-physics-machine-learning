# Adversarial Code, Math & Upstream Fidelity Audit — Review Pass 2

- **Date**: 2026-12-18
- **Reviewer**: Independent Adversarial Auditor (ignoring Review Pass 1; inspecting all files in `src/collider_ml/`, `scripts/`, `configs/`, `tests/`, `docs/`, `site/`, `paper/`, `README.md`, installed `.venv/Lib/site-packages/{lgatr,lloca,omnilearned}`, official `best_model_pretrain_s.pt` checkpoint, and live arXiv API)
- **Scope**: Pre-training code, mathematical soundness, anti-leakage/reward-hacking audit, upstream library fidelity, security, and citation verification.
- **Status**: **All 9 Critical, 13 Major, and 11 Polish issues resolved & regression-tested before launching `T1-M1`.**

---

## Summary of Findings & Verified Resolutions

### Critical Issues (9/9 Resolved)

| ID | Issue Identified | Exact Location | Resolution Implemented |
| :---: | :--- | :--- | :--- |
| **C1** | `OmniLearnedHybrid` defaulted to `attention_backend="auto"`, triggering Triton `flex_attention` on Windows CUDA where `triton` is unavailable (`ModuleNotFoundError: triton`). | `omnilearned_wrapper.py` | Auto-select `"sdpa"` whenever `importlib.util.find_spec("triton") is None`; added CUDA forward regression test. |
| **C2** | `OmniLearnedHybrid` used `PET2` class defaults `K=15, num_coord=3` instead of official pretrain/finetune CLI config `K=10, num_coord=2` (2D $(\Delta\eta,\Delta\phi)$ kNN). | `omnilearned_wrapper.py` | Explicitly passed `num_coord=2, K=10` to `PET2(...)`. |
| **C3** | `OmniLearnedHybrid` hardcoded `pid=False, add_info=False`, discarding pretrained `pid_embed (9, D)` and `add_embed (4 -> D)` on `QG_exp` and `JetClass`. | `omnilearned_wrapper.py` | Auto-enabled `pid=True` on `qg_exp`/`jetclass*` and `add_info=True` on `jetclass*`, mapping `part_extra` into sorted discrete PID indices `0..8` (`0`=pad) and `[tanh(d0), d0err, tanh(dz), dzerr]`. |
| **C4** | `UpstreamLLoCaWrapper` (`T1-B3`) multiplied by `frames.inv` instead of `frames.matrices` (double-boosting by $\Lambda^2$, FP64 error `1.016`) and fed dense padded dummy `[1,0,0,0]` tokens into `EquiEdgeConv` (padding leak `0.0095`). | `baselines.py` | Rewrote `UpstreamLLoCaWrapper.forward` to pack strictly valid tokens with `ptr`, run `framesnet` on sparse valid tokens, transform via official `TensorRepsTransform(TensorReps("1x1n"))` (`frames.matrices`), and unpack padded frames to `I_4`; added FP64 equivariance + padding-leak regression test. |
| **C5** | `_jetclass_root_to_csr` wrote files in alphabetical class order, causing class-imbalanced prefixes in `max_val_batches`, linear probes, boost sweeps, and sample jets. | `download.py` | Interleaved JetClass `.root` files round-robin across all 10 classes so every prefix is class-balanced. |
| **C6** | Unsafe `arr[col].layout.content` flattening in `_jetclass_root_to_csr` ignored `entry_stop` slices and could misalign offsets. | `download.py` | Replaced with `ak.to_numpy(ak.num(..., axis=1))` and `ak.to_numpy(ak.flatten(..., axis=1))` plus strict `len(p4_block) == int(counts.sum())` assertion. |
| **C7** | Eager loading of 10M+20M JetClass splits + unbounded `all_features` collection would OOM (>77 GB) on 32 GB RAM. | `datasets.py`, `trainer.py`, `pipeline.py` | Added automatic lazy HDF5-backed mode in `CSRJetDataset` for `>2M` jets and `max_feature_samples` cap in `evaluate_loader`. |
| **C8** | `convert_top_h5_to_csr` checked wrong PyTables metadata attribute (`_items` vs `_kind`) and fell back silently to `label_col=-1` without label assertions. | `download.py` | Parsed `ds.attrs[f"{int_field}_kind"]` / `non_index_axes` and added strict binary-balance assertion `set(unique) == {0, 1}` and `0.45 < mean < 0.55`. |
| **C9** | 11+ author/title mismatches in `paper/references.bib` and `paper/main.tex` (e.g., `2609.08381`, `2608.02735`, `2512.17011`, `2511.15779`, `2510.24066`, `2606.21790`, `2603.08802`). | `paper/references.bib`, `paper/main.tex`, `losses.py` | Verified every entry directly against the live arXiv REST API (`export.arxiv.org/api/query`) and replaced all BibTeX entries and inline citations verbatim. |

### Major Issues (13/13 Resolved)

| ID | Issue Identified | Resolution Implemented |
| :---: | :--- | :--- |
| **M1** | `np.interp` in `background_rejection_at_tpr` selected the rightmost (worst) FPR on exact `tpr == target_tpr` plateaus. | Replaced with `np.searchsorted(tpr, target_tpr, side="left")` matching `omnilearned/metrics.py:29` + linear interpolation strictly between adjacent steps; added plateau unit test. |
| **M2** | `BlockNormAdamW._spectral_norm` power iteration from `ones` collapsed to `eps=1e-7` on zero-row-sum matrices ($2\times 10^7\times$ update explosion). | Replaced with exact `torch.linalg.matrix_norm(mat.float(), ord=2).clamp(min=eps)`; added zero-row-sum regression test. |
| **M3** | Weight decay applied to `cls_tokens_s`, `cls_v_scales`, `bias_gate`, and `PET2.body.token`. | Added `_is_no_decay_param` honoring `model.no_weight_decay()` and excluding tokens, gates, scales, norms, and biases across all optimizers. |
| **M4** | `apply_lora_to_pet2` skipped `omnilearned.attention.Attention.in_proj_weight` (raw `nn.Parameter`), leaving all QKV projections frozen in `T2-M4`. | Added `LoRAOmniAttention` wrapping both `in_proj_weight` (QKV) and `out_proj`; added LoRA QKV gradient test. |
| **M5** | Track-2 configs used `adamw 1e-4` instead of official differential Lion (`1e-5` body / `5e-5` head, `wd=0, betas=(0.95,0.98)`); `t2_b1` forced `use_tta=true`; TTA recomputed `equiv_branch` 4× identically. | Added `body_lr_factor` + `betas` support in `build_optimizer`, updated `t2_b1`/`t2_m1` configs, separated `t2_b1` no-TTA baseline, and hoisted `_compute_equiv_delta` outside the 4-view TTA loop. |
| **M6** | `SmoothPartialAUCLoss` deviated from preregistered top-$q=10\%$ softplus (`m=1.0, tau=0.5, lambda=0.1`). | Aligned `SmoothPartialAUCLoss` and `configs/t1_m3_top_pauc.yaml` verbatim with `reports/preregistration.md` §3.5. |
| **M7** | `eval_only=True` silently evaluated random untrained weights if `best.pt` was absent; `predictions.npz` hardcoded `D:/AI/...`. | Raised `FileNotFoundError` on missing checkpoint in `eval_only=True` and passed configured `checkpoint_dir` through `evaluate_and_diagnose_phase`. |
| **M8** | `run_lorentz_boost_sweep` rotated inputs at $\gamma=1.0$ and omitted preregistered relative logit invariance error. | Used identity at $\gamma=1.0$, pure boosts (`include_rotation=False`) for $\gamma > 1$, and logged `rel_logit_err_mean` / `rel_logit_err_max`. |
| **M9** | Linear probes compared 512-dim `[cls_s, slog(<v,v>_M)]` against 96-dim pure scalar `h_s`. | Exposed `last_scalar_features` on `ExtendedLGATrSlim` and logged both `linear_probes` and `linear_probes_scalar_only`. |
| **M10** | `unbiased_distance_correlation` took `sqrt` per block before averaging (positive Jensen bias near DCorr=0). | Averaged unbiased U-statistics `dcov2_xy/xx/yy` across blocks before taking `sqrt` and computed leave-one-block-out jackknife SE. |
| **M11** | `site/index.html` crashed on `null` metrics (`!== undefined`) and rendered raw `$O(1,3)$`. | Fixed all `!= null` guards, added `fmtInt()`, and replaced raw LaTeX with `<em>O</em>(1,3)`. |
| **M12** | `docs/reproducibility.md` CLI mismatch, missing `server.py` `__main__`, wildcard/drive-prefix bypass on `run_id`, unescaped `innerHTML`. | Enforced `re.fullmatch(r"[A-Za-z0-9_-]+", run_id)` + `.resolve()` containment, added `esc()` HTML escaping, added `server.py` `__main__` + `evaluate.py --checkpoint`, and synced `docs/reproducibility.md`. |
| **M13** | `T1-C1b` across-jet eval feature-shuffle control was not wired to `test_ds`. | Added `shuffle_test_features` option in `data:` config wired directly to `test_ds`. |

### Polish Items (11/11 Resolved)
- Fixed `_freeze_dead_tail_coupled` when `use_coupled_glu=False`, guarded empty-jet rows in `BiasedSlimSelfAttention`, sped up `stratified_bootstrap_binary` ~10× via single-sort vectorized `cumsum`, guarded empty `hist_pass` in `compute_mass_sculpting_audit`, fixed mid-epoch resume epoch counter, built a distinct 3-column academic `neurips_poster.png`, added `OmniLearned` Acc/AUC to `PUBLISHED_REFS`, exported compact weights-only `model_weights.pt` in `upload_hf.py`, added unmodified `LGATrSlim` GLU chunk support in `infer_split_chunks`, removed stub in `__init__.py`, and synced `README.md`, `runs.md`, `lund_bias.py` docstrings, and `dashboard/static/index.html`.
