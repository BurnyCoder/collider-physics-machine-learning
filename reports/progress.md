# Live Project Progress Report

- **Last Updated**: 2026-12-19 01:18 CET
- **Overall Progress**: ~38% complete (Phases 1–4 complete; Phase 5 active — `T1-M1` passed warmup at **`step 5,000 / 200,000`** with **`val_auc = 0.97737, acc = 92.41%, R50 = 179.0, R30 = 594.5, ECE = 0.0029`** in a 37-second CUDA Graph validation pass; `OmniLearned-m` downloaded; live balanced dashboard screenshot captured and added to `README.md`).
- **Completed**:
  - PRs #1–#9 merged to `main` (`40/40` pytest passing, `0` ruff errors).
  - Official Top Tagging CSR prepared (`D:\AI\shared\datasets\collider\top\csr`, MD5-verified), `OmniLearned-s` (`34.6 MB`) and `OmniLearned-m` (`633.5 MB`) downloaded to `D:\AI\shared\models\omnilearned`.
  - **Full-split Zenodo `2603256` integrity audit completed**: uncovered **`4,727` (`1.1700%`)** exact multi-constituent train–test duplicates (`4,692` train–val, `1,569` val–test), verified raw row-for-row (`test[672] == train[629567]`); automated `test_metrics_dedup` sensitivity co-reporting added to `pipeline.py`.
  - **Strict IEEE FP32 Shared-Pool CUDA Graph + Unbiased Throughput Engine**: eliminated Windows WDDM's 256 ms/micro-batch launch overhead (`max_gdiff = 0.00e+00`, `allow_tf32=False` enforced), raising `T1-M1` throughput **`2.78×`** (`1.60 -> 4.44 steps/sec`, `68% -> 99%` GPU util) while slashing total GPU memory from `7.53 -> 4.33 GiB` (zero WDDM paging).
- **Currently Doing**:
  - **`T1-M1`** (`configs/t1_m1_top.yaml`, `ExtendedLGATrSlim`, `2,717,268` params, pure FP32, Lion `3e-5`, `B_micro=32×4=128`, CUDA Graphs) actively training on RTX 5070 Laptop GPU (`step 5,200+ / 200,000`, `val@2500: AUC=0.95987, R50=47.2, R30=119.8` $\to$ `val@5000: AUC=0.97737, R50=179.0, R30=594.5, ECE=0.0029`, `vram_peak = 2.31 GiB`, `99%` GPU util, `59.7 W`, `69°C`).
  - Live FastAPI dashboard daemon running at `http://127.0.0.1:8765` (screenshot saved to `assets/figures/dashboard_screenshot.png`).
  - Streaming-downloading official `OmniLearned-l` checkpoint (`4.45 GB`) to `D:\AI\shared\models\omnilearned` on disk/network (zero GPU impact) to prep Track 2 `T2-M4`.
- **Not Done / Planned**: Complete `T1-M1` training + full 404k test eval + HF upload + Review Pass 3 $\to$ fast controls (`T1-C1a/b`, `T1-C2`) $\to$ `T1-M2`, `T1-M3`, `T1-M4a/b` $\to$ baselines (`T1-B1..B5`) $\to$ ablations (`T1-A1..A5a`) $\to$ 5-seed `T1-S1` $\to$ Track 2 (`T2-M1`, `T2-B1`, `T2-M2..M4`, `T2-S1`) $\to$ scripted `reports/paper.pdf`, GitHub Pages UI, and final audit.
- **Runs Completed / Left**: `0` full benchmark runs finished, **`1` (`T1-M1`) actively training (step 5,200+/200,000)**, `33` Tier-1 Core + `12` Tier-2 Extended remaining.
- **Estimated Remaining Time**: ~12.0 hours for full 200,000 steps of `T1-M1` (`4.44 steps/sec`, `200k` steps = ~21 epochs).
- **Positive / Negative Empirical Results So Far**:
  - *Positive*: `T1-M1` jumped from **`AUC = 0.95987, R50 = 47.2, R30 = 119.8` (step 2,500)** $\to$ **`AUC = 0.97737, R50 = 179.0, R30 = 594.5, ECE = 0.0029` (step 5,000, still 53% of epoch 1)**, classifying all 8 canonical validation jets (4 QCD including hard high-mass 157–227 GeV QCD + 4 Top) correctly! Live irrep spectral ratio $R = \sigma_v / \sigma_s$ empirically confirmed a **$20\text{–}40\times$ early gradient mismatch** (`1.80 -> 0.025–0.058`) directly motivating $H_4$ (`T1-M2`).
  - *Negative / Integrity findings*: TF32 matmul degraded $\gamma=2$ $O(1,3)$ Lorentz equivariance by **300×** (`1.18e-4 -> 3.85e-2`) -> programmatically banned for Track 1; official Zenodo `2603256` Top Tagging dataset contains `4,727` (`1.1700%`) exact train–test duplicate jets -> co-reported via `test_metrics_dedup`.
- **Cost & Hardware Telemetry**: `\$0.00` spent; NVIDIA GeForce RTX 5070 Laptop GPU (`vram_peak = 2.31 GiB`, `4.33/8.15 GiB` total GPU mem, `99%` util, `69°C`, `59.7 W`), AMD Ryzen 7 260, `27.6/31.3 GB` RAM.
