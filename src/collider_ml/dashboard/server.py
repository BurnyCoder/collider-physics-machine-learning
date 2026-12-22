"""FastAPI server streaming live metrics, hardware telemetry, jet predictions, and logs.

Global context:
    Reads the configured JSONL, sample file and matching timestamped log in read-only mode.
    Launch via `uv run uvicorn collider_ml.dashboard.server:app --port 8765`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import deque
from pathlib import Path
from typing import Any

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

STATIC_DIR = Path(__file__).parent / "static"
load_dotenv(override=False)


def chart_rows(rows: list[dict], limit: int) -> list[dict]:
    """Keep endpoints and sparse validation points first. Sample by logging order."""
    if len(rows) <= limit:
        return rows
    chosen = {0, len(rows) - 1}
    for validation in (True, False):
        candidates = [
            i
            for i, r in enumerate(rows)
            if i not in chosen and ("val_loss" in r or "val_roc_auc" in r) == validation
        ]
        count = min(limit - len(chosen), len(candidates))
        if count == 1:
            chosen.add(candidates[-1])
        elif count > 1:
            for j in range(count):
                chosen.add(candidates[round(j * (len(candidates) - 1) / (count - 1))])
    return [rows[i] for i in sorted(chosen)]


def _read_json(path: Path, default):
    """Avoid following symlinks or displaying partially written metadata."""
    if path.is_file() and path.resolve().parent == path.parent.resolve():
        try:
            return json.loads(path.read_bytes())
        except (json.JSONDecodeError, UnicodeDecodeError, FileNotFoundError):
            pass
    return default


def _logs_dir() -> Path:
    """Resolve logs directory from environment (`LOGS_DIR`) or default `./logs`."""
    return Path(os.environ.get("LOGS_DIR", "logs"))


def _results_dir() -> Path:
    """Resolve results directory from environment (`RESULTS_DIR`) or default `./results`."""
    return Path(os.environ.get("RESULTS_DIR", "results"))


app = FastAPI(title="Collider Physics ML — Live Training & Evaluation Dashboard")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    """Serve the interactive single-page monitoring UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/runs")
def list_runs() -> dict[str, Any]:
    """List all discovered runs from `logs/*_metrics.jsonl` sorted by most recently updated."""
    ldir = _logs_dir()
    if not ldir.exists():
        return {"runs": []}
    files = sorted(ldir.glob("*_metrics.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    runs = []
    for f in files:
        run_id = f.name[: -len("_metrics.jsonl")]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id) or f.is_symlink():
            continue
        runs.append(
            {
                "run_id": run_id,
                "updated_ts": f.stat().st_mtime,
                "size_bytes": f.stat().st_size,
            }
        )
    return {"runs": runs}


@app.get("/api/runs/{run_id}")
def get_run_state(run_id: str, max_points: int = 2000, log_lines: int = 80) -> dict[str, Any]:
    """Return time-series metrics, latest sample jet predictions, and live log tail for `run_id`."""
    if not 2 <= max_points <= 100_000 or not 1 <= log_lines <= 10_000:
        raise HTTPException(status_code=400, detail="Invalid telemetry limits")
    # Strict allowlist blocks path traversal, Windows drive letters, and glob wildcards (M12)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise HTTPException(status_code=400, detail="Invalid run_id")
    ldir = _logs_dir().resolve()
    metrics_path = (ldir / f"{run_id}_metrics.jsonl").resolve()
    if ldir != metrics_path.parent or not metrics_path.is_file():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

    records: list[dict[str, Any]] = []
    invalid_rows = 0
    latest_train, latest_validation = {}, {}
    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                invalid_rows += 1
                continue
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("step"), int)
                or any(isinstance(v, float) and not math.isfinite(v) for v in row.values())
            ):
                invalid_rows += 1
                continue
            records.append(row)
            if "loss_total" in row:
                latest_train = row
            if "val_loss" in row or "val_roc_auc" in row:
                latest_validation = row

    # Read latest sample jet inputs/outputs if present
    samples_path = ldir / f"{run_id}_samples.json"
    samples = _read_json(samples_path, [])

    # Tail the most recent text log file for this run_id
    pattern = re.compile(rf"{re.escape(run_id)}_\d{{8}}_\d{{6}}\.log")
    log_files = sorted(
        p for p in ldir.glob(f"{run_id}_*.log") if pattern.fullmatch(p.name) and not p.is_symlink()
    )
    tail: list[str] = []
    if log_files:
        # The suffix is a sortable local timestamp. Bound memory by the tail length.
        with log_files[-1].open(encoding="utf-8", errors="replace") as stream:
            tail = [line.rstrip() for line in deque(stream, maxlen=log_lines)]

    # Include final test summary JSON if evaluation has already completed
    result_path = _results_dir() / f"{run_id}.json"
    final_result = _read_json(result_path, None)
    if not isinstance(final_result, dict) or final_result.get("run_id") != run_id:
        final_result = None

    return {
        "run_id": run_id,
        "records": chart_rows(records, max_points),
        "total_records": len(records),
        "invalid_rows": invalid_rows,
        "latest_train": latest_train,
        "latest_validation": latest_validation,
        "samples": samples if isinstance(samples, list) else [],
        "log_tail": tail,
        "final_result": final_result,
    }


def main() -> None:
    """Launch the local FastAPI monitoring server via `python -m collider_ml.dashboard.server`."""
    parser = argparse.ArgumentParser(
        description="Run local real-time collider-ml monitoring dashboard."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("DASHBOARD_PORT", "8765")))
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
