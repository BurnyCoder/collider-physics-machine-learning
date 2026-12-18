# Reproducibility & Verification Guide

## Environment Setup
```powershell
git clone https://github.com/BurnyCoder/collider-physics-machine-learning.git
cd collider-physics-machine-learning
Copy-Item .env.example .env  # edit DATA_DIR / CHECKPOINT_DIR as desired
uv sync
```

## Automated Test Suite
```powershell
uv run pytest tests/ -v
uv run ruff check src/ tests/ scripts/
```

## Training, Evaluation & Single-Command Artifact Regeneration
```powershell
# Smoke run (CPU/GPU, <60s)
uv run python scripts/train.py --config configs/smoke_track1.yaml

# Full Track-1 main model (resumable across OS restarts)
uv run python scripts/train.py --config configs/t1_m1_top.yaml

# Evaluate frozen checkpoint on held-out test split + diagnostics
uv run python scripts/evaluate.py --config configs/t1_m1_top.yaml --checkpoint <path/to/best.pt>

# Regenerate ALL paper tables, README tables, figures, and site JSON from results/
uv run python scripts/regenerate_all.py
```

## Live Monitoring Dashboard
```powershell
uv run python -m collider_ml.dashboard.server --port 8765
```
Open `http://127.0.0.1:8765` to view live loss, AUC, $R_{50}$, $R_{30}$, GPU VRAM/utilization, and real-time jet predictions.
