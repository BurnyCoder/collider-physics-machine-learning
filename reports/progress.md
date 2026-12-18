# Live Project Progress Report

- **Last Updated**: 2026-12-19 00:39 CET
- **Overall Progress**: ~35% complete (Phases 1–4 complete; Phase 5 active — `T1-M1` actively training cleanly past step 1,800/200,000, live dashboard verified visually with 0 console errors, unbiased throughput engine & full-split duplicate audit implemented and tested `36/36` passing).
- **Completed**:
  - PRs #1–#5 merged to `main` (reviews, preregistration, modular codebase, Review Pass 1 & 2 audits, Hugging Face collection live at `BurnyCoder / Collider Physics ML Hillclimbing`).
  - Official Top Tagging CSR prepared (`D:\AI\shared\datasets\collider\top\csr`, MD5-verified) & `OmniLearned-s` verified (`100.00%` body weight match).
  - **Full-split Zenodo `2603256` integrity audit completed**: uncovered **`4,727` (`1.1700%`)** exact multi-constituent train–test duplicates (`4,692` train–val, `1,569` val–test), verified raw row-for-row (`test[672] == train[629567]`); automated `test_metrics_dedup` sensitivity co-reporting added to `pipeline.py`.
  - **Unbiased throughput engine (`PR #6`)**: implemented `WithinMacroBatchLengthSampler` (`2.08x` FLOPs reduction with exact `< 1e-4` IID macro-batch gradient identity, avoiding naive bucketing's `sig_frac` class confounder), canonical `LengthSortedBatchSampler` (`3.34x` faster eval + exact index restoration + identical 8 canonical sample jets), `ThreadedPrefetchLoader`, `pad_to_multiple_of=8`, and all remaining Tier-1 Core YAML configs (`36/36` CPU tests passing, 0 ruff errors).
- **Currently Doing**:
  - **`T1-M1`** (`configs/t1_m1_top.yaml`, `ExtendedLGATrSlim`, `2,717,268` params, pure FP32, Lion `3e-5`) actively running on RTX 5070 Laptop GPU (`step 1800/200000`, `loss: 1.1025 -> 0.2222`, `vram_peak = 3.48 GiB`, `68%` GPU util, `58 W`, `75°C`); approaching first validation + atomic checkpoint at `step 2500` (~7 min away).
  - Live FastAPI dashboard daemon running at `http://127.0.0.1:8765` (visually verified cleanly in browser).
  - Next immediate step right after step 2500 checkpoint: benchmark our merged unbiased `WithinMacroBatchLengthSampler (B32x4) + ThreadedPrefetchLoader` throughput on RTX 5070 and seamlessly resume `T1-M1` from `latest.pt` at ~2.5–3× higher speed!
- **Not Done / Planned**: Complete `T1-M1` training + full 404k test eval + HF upload + Review Pass 3 $\to$ fast controls (`T1-C1a/b`, `T1-C2`) $\to$ `T1-M2`, `T1-M3`, `T1-M4a/b` $\to$ baselines (`T1-B1..B5`) $\to$ ablations (`T1-A1..A5a`) $\to$ 5-seed `T1-S1` $\to$ Track 2 (`T2-M1`, `T2-B1`, `T2-M2..M4`, `T2-S1`) $\to$ scripted `reports/paper.pdf`, GitHub Pages UI, and final audit.
- **Runs Completed / Left**: `0` full benchmark runs finished, **`1` (`T1-M1`) actively training (step 1,800/200,000)**, `33` Tier-1 Core + `12` Tier-2 Extended remaining.
- **Estimated Remaining Time**: ~7 min to `T1-M1` step-2500 first validation & atomic checkpoint; then ~10–14 h for full 200k steps after activating unbiased `WithinMacroBatchLengthSampler (B32x4) + ThreadedPrefetchLoader` resume (down from ~34 h unbucketed!).
- **Positive / Negative Empirical Results So Far**:
  - *Positive*: `T1-M1` training loss dropped cleanly `1.1025 -> 0.2222` in the first 1,800 steps (still at `lr=1.08e-5` inside warmup); live irrep spectral ratio $R = \sigma_v / \sigma_s$ empirically confirmed a **$20\text{–}40\times$ early gradient mismatch** (`1.80 -> 0.025–0.058`) directly motivating $H_4$ (`T1-M2`).
  - *Integrity discovery*: Official Zenodo `2603256` Top Tagging dataset contains `4,727` (`1.1700%`) exact train–test duplicate jets — we co-report official 404k and deduplicated 399,273 test metrics on every run.
- **Cost & Hardware Telemetry**: `\$0.00` spent; NVIDIA GeForce RTX 5070 Laptop GPU (`vram_peak = 3.48 GiB`, `6.8/8.15 GiB` total GPU mem, `68%` util, `75°C`, `57.8 W`), AMD Ryzen 7 260 (`40%` CPU), `26.6/31.3 GB` RAM.
