# AGENTS.md — Repository Map & Conventions

## Project Goal
Two-track scientific hillclimbing of collider physics jet-tagging models on local hardware (RTX 5070 Laptop 8 GB VRAM, zero cloud cost):
- **Track 1 (From-Scratch Explicit Lorentz Equivariance)**: Surgical, zero-initialized extensions to `lgatr.nets.slim.LGATrSlim` (`heidelberg-hepml/lgatr`): promoted `C2` (`SlimRMSNorm` + coupled vector–scalar GLU + exact FP64 $O(1,3)$-invariant smooth-floor Jet-Rest-Frame Lund-Plane pairwise attention bias + 12-block global token) with shape-batched FP32 `SplitBlockMuon` / `BlockNorm-AdamW` (`PerGradeRMSNorm` and end-only CaiT `ClassAttn` were Stage-1 falsified under raw `aux=none`).
- **Track 2 (Pretrained Foundation Model Hybridization)**: Exact detector-plane symmetry TTA and zero-initialized Lorentz-equivariant residual adaptation / dual-paradigm fusion built on official `OmniLearned` checkpoints (`ViniciusMikuni/OmniLearned`).

## Directory Structure
- `src/collider_ml/`: Modular Python package (`pipeline.py` top-level wrapper, `data/`, `models/`, `training/`, `evaluation/`, `dashboard/`).
- `configs/`: YAML experiment configurations for smoke tests, Track 1, and Track 2.
- `scripts/`: CLI entrypoints (`train.py`, `evaluate.py`, `compute_paired_bootstraps.py`, `regenerate_all.py`, `upload_hf.py`).
- `tests/`: Pytest suite covering $O(1,3)$ equivariance, zero-init baseline identity, irrep-block optimizer norms, data integrity / zero leakage, metric accuracy, and checkpoint resumability.
- `reports/`: Literature review, SoTA review, standardized methods review, preregistration, run matrix, progress log, NeurIPS-style adversarial reviews (`reports/reviews/`), per-experiment logs (`reports/experiments/`), `summary.md`, and compiled `paper.pdf`.
- `paper/`: LaTeX source (`main.tex`, scripted macros in `paper/generated/`).
- `site/`: Interactive HTML/JS visualization explorer deployed live to GitHub Pages (`https://burnycoder.github.io/collider-physics-machine-learning/`).
- `results/`: Raw JSON metric outputs, bootstrap CIs, linear probe scores, and sample jet predictions (single source of truth for `scripts/regenerate_all.py`).
- `logs/`: Timestamped training/evaluation logs and live JSONL streams for the dashboard.
- `docs/`: Technical documentation (`architecture.md`, `datasets.md`, `reproducibility.md`).

## Non-Negotiable Engineering & Scientific Rules
1. **Single-source numbers**: Never hand-type experimental metrics into `README.md`, `paper/main.tex`, or `site/`. Always regenerate via `uv run python scripts/regenerate_all.py`.
2. **FP32 for Track-1 equivariant models**: Per [arXiv:2608.02735](https://arxiv.org/abs/2608.02735) §2.2, `bf16` AMP degrades Lorentz-equivariant transformers; Track 1 defaults to FP32 with gradient accumulation to stay $\le 5.2\text{ GB}$ VRAM.
3. **Zero test leakage**: All tuning, early stopping, and checkpoint selection use `val` only; `test` is evaluated once per frozen checkpoint.
4. **Upstream reuse**: Import `lgatr`, `lloca`, and upstream `tagging-guide` / `OmniLearned` components verbatim wherever no scientifically justified modification exists.
5. **Storage hygiene**: Large datasets and checkpoints live in `D:\AI\...` (configured via `.env`), never committed to Git.
6. **Git workflow**: Commit functional units on feature branches, open PRs, and merge cleanly into `main`. Never commit credentials or `.env`.
