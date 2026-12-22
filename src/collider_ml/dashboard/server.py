"""FastAPI server streaming live metrics, hardware telemetry, jet predictions, and logs.

Global context:
    Reads `logs/<run_id>_metrics.jsonl`, `logs/<run_id>_samples.json`, and `logs/<run_id>*.log`
    in read-only mode so monitoring never blocks or contends with GPU training loops.
    Launch via `uv run uvicorn collider_ml.dashboard.server:app --port 8765`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

STATIC_DIR = Path(__file__).parent / "static"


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
    if ldir not in metrics_path.parents or not metrics_path.exists():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

    records: list[dict[str, Any]] = []
    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if len(records) > max_points:
        step = max(1, len(records) // max_points)
        records = records[::step] + ([records[-1]] if records[-1] is not records[::step][-1] else [])

    # Read latest sample jet inputs/outputs if present
    samples_path = ldir / f"{run_id}_samples.json"
    samples: list[dict[str, Any]] = []
    if samples_path.exists():
        try:
            samples = json.loads(samples_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            samples = []

    # Tail the most recent text log file for this run_id
    log_files = sorted(ldir.glob(f"{run_id}*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    tail: list[str] = []
    if log_files:
        lines = log_files[0].read_text(encoding="utf-8", errors="replace").splitlines()
        tail = lines[-log_lines:]

    # Include final test summary JSON if evaluation has already completed
    result_path = _results_dir() / f"{run_id}.json"
    final_result: dict[str, Any] | None = None
    if result_path.exists():
        try:
            final_result = json.loads(result_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            final_result = None

    return {
        "run_id": run_id,
        "records": records,
        "samples": samples,
        "log_tail": tail,
        "final_result": final_result,
    }


def main() -> None:
    """Launch the local FastAPI monitoring server via `python -m collider_ml.dashboard.server`."""
    parser = argparse.ArgumentParser(description="Run local real-time collider-ml monitoring dashboard.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("DASHBOARD_PORT", "8765")))
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
