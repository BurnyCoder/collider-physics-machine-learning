# Live Project Progress Report

- **Last Updated**: 2026-12-19 00:18 CET
- **Overall Progress**: ~32% complete (Phases 1–4 complete: full-text reviews, preregistration, Review Pass 1, modular codebase + 32/32 tests + live dashboard, Review Pass 2 audit & all 9 Critical / 13 Major / 11 Polish resolutions, Top Tagging CSR prepared on `D:\AI`; starting Phase 5 Track 1 first main run `T1-M1`!)
- **Completed**:
  - PR #1 (repo init, reviews, preregistration), PR #2 (Review Pass 1 design audit), PR #3 (modular codebase + 27 tests + dashboard + regenerator), and PR #4 (Review Pass 2 code/math/upstream fidelity audit — 9 Critical, 13 Major, 11 Polish fixed + 5 new regression tests -> **32/32 passing**, zero ruff issues).
  - Official Top Tagging dataset (Zenodo `2603256`: 1,211,000 train / 403,000 val / 404,000 test) MD5-verified and converted to compact `.csr.h5` on `D:\AI\shared\datasets\collider\top\csr` (`950.4 MB` train in RAM).
  - Official `OmniLearned-s` (`best_model_pretrain_s.pt`, 34.6 MB) downloaded to `D:\AI\shared\models\omnilearned` and verified (`100.00%` body weight match, Windows CUDA `sdpa` verified).
- **Currently Doing**: Merging PR #4, creating the Hugging Face collection (`BurnyCoder / Collider Physics ML Hillclimbing`), launching the local FastAPI monitoring dashboard (`http://127.0.0.1:8765`), and launching **`T1-M1`** (first single-seed Track-1 main model: Extended `L-GATr-slim`, pure FP32, Lion, Top Tagging) per strict `02-order-of-work.md` order!
- **Not Done / Planned**: Track 1 (`T1-M1` -> fast controls `T1-C1a/b`, `T1-C2` -> `T1-M2`, `T1-M3`, `T1-M4a/b` -> baselines `T1-B1..B5` -> ablations `T1-A1..A5a` -> 5-seed `T1-S1`), Track 2 (`T2-M1` -> `T2-B1` -> `T2-M2..M4`), scripted `reports/paper.pdf`, GitHub Pages deployment, and Hugging Face uploads.
- **Runs Completed / Left**: `0` full benchmark runs finished, **`1` (`T1-M1`) launching now**, `33` Tier-1 Core + `12` Tier-2 Extended remaining.
- **Estimated Remaining Time**: ~8–11 hours for `T1-M1` (200k steps at `B_micro=64 x 2 = 128`, pure FP32, `checkpoint_blocks=False`, ~2.04 GiB VRAM on RTX 5070 Laptop GPU).
- **Current Wait**: Monitoring `T1-M1` early training curve (first 1,000–5,000 steps) to confirm clean loss/AUC/R50/R30 progression and VRAM stability before letting it run to completion.
- **Positive / Negative Empirical Results So Far**: Pre-training verification confirmed `< 1e-9` FP64 $O(1,3)$ equivariance on `ExtendedLGATrSlim` and `< 1e-8` on packed `LLoCa`, 100% `OmniLearned-s` body weight match, and uncovered ~0.05% upstream duplicate jets inside official Zenodo `2603256` Top Tagging splits.
- **Cost & Hardware Telemetry**: `\$0.00` spent; RTX 5070 Laptop 8 GB (~2.04 GiB expected peak VRAM), AMD Ryzen 7 260, 32 GB RAM.
