"""Shared configuration, deterministic seeding, timestamped logging, and hardware telemetry.

Global context:
    The training and evaluation pipelines use these helpers for environment overrides,
    terminal and file logging and selected resource counters. See reports/runs.md for
    the actual runs and missing measurements.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from dotenv import load_dotenv


def load_project_env(env_path: Path | None = None) -> dict[str, str]:
    """Load `.env` variables and return resolved project paths.

    Global context:
        Keeps large datasets and checkpoints on `D:\\AI` outside Git while keeping
        all code and reports inside the repository root.
    """
    # Load `.env` from the repository root without overriding explicit shell variables
    # Ref: https://github.com/theskumar/python-dotenv
    load_dotenv(dotenv_path=env_path, override=False)
    defaults = {
        "DATA_DIR": "D:/AI/shared/datasets/collider",
        "CHECKPOINT_DIR": "D:/AI/collider-physics-machine-learning/checkpoints",
        "PRETRAINED_DIR": "D:/AI/shared/models/omnilearned",
        "RESULTS_DIR": "./results",
        "LOGS_DIR": "./logs",
        "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
        "SEED": "42",
        "DASHBOARD_PORT": "8765",
        "HF_OWNER": "BurnyCoder",
        "HF_COLLECTION_TITLE": "Collider Physics ML Hillclimbing",
    }
    return {k: os.environ.get(k, v) for k, v in defaults.items()}


def seed_everything(seed: int) -> None:
    """Seed Python, the legacy NumPy RNG and PyTorch on CPU and CUDA.

    Global context:
        Explicit NumPy Generators need their own seeds. Seeding alone cannot guarantee
        identical CUDA kernels or exact replay across software and hardware changes.
    Ref: https://pytorch.org/docs/stable/notes/randomness.html
    """
    # Seed Python built-in PRNG for data shuffling and sampling helpers
    random.seed(seed)
    # Seed NumPy global PRNG for dataset subsampling and bootstrap routines
    np.random.seed(seed)
    # Seed PyTorch CPU and all CUDA devices for weight init and dropout masks
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logger(name: str, log_dir: str | Path = "logs", run_id: str = "run") -> tuple[logging.Logger, Path]:
    """Configure a timestamped dual-stream logger writing to stdout and `logs/<run_id>_<ts>.log`.

    Global context:
        Provides real-time, uncut console and file logs for all training/eval runs.
    """
    # Ensure the log directory exists before opening the file handler
    log_path_dir = Path(log_dir)
    log_path_dir.mkdir(parents=True, exist_ok=True)
    # Filenames and telemetry use the local wall clock at second resolution.
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_path_dir / f"{run_id}_{ts}.log"

    logger = logging.getLogger(f"{name}.{run_id}.{ts}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    # Format each log line with the time, level and message.
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    # Stream immediately to stdout for real-time terminal visibility
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    # Write identically to the timestamped log file in UTF-8
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger, log_file


def device_usage(index: int) -> dict[str, float]:
    """Query device-wide usage without treating unavailable driver readings as zero.

    https://docs.pytorch.org/docs/2.11/generated/torch.cuda.utilization.html
    https://docs.pytorch.org/docs/2.11/generated/torch.cuda.device_memory_used.html
    """
    try:
        from pynvml import NVMLError
    except ImportError:
        return {}
    try:
        busy = torch.cuda.utilization(index)
        used = torch.cuda.device_memory_used(index)
    except (RuntimeError, NVMLError, OSError):
        return {}
    if not (0 <= busy <= 100 and 0 < used < math.inf):
        return {}
    return {"gpu_percent": busy, "device_used_gib": round(used / 2**30, 3)}


def get_hardware_telemetry(device: torch.device | str = "cuda") -> dict[str, Any]:
    """Capture current GPU VRAM, system RAM, and CPU utilization metrics.

    Global context:
        Sample host usage and PyTorch's memory counters in GiB. Allocation and
        reservation differ. No device-wide memory cap is enforced here.
        https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management
    """
    # Read host virtual memory and CPU utilization via psutil
    vm = psutil.virtual_memory()
    stats: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_used_gb": round(vm.used / (1024**3), 2),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "gpu_name": None,
        "vram_allocated_gb": 0.0,
        "vram_reserved_gb": 0.0,
        "vram_peak_gb": 0.0,
        "vram_total_gb": 0.0,
    }
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        stats["gpu_name"] = props.name
        stats.update(device_usage(idx))
        stats["vram_allocated_gb"] = round(torch.cuda.memory_allocated(idx) / (1024**3), 3)
        stats["vram_reserved_gb"] = round(torch.cuda.memory_reserved(idx) / (1024**3), 3)
        stats["vram_peak_gb"] = round(torch.cuda.max_memory_allocated(idx) / (1024**3), 3)
        stats["vram_total_gb"] = round(props.total_memory / (1024**3), 3)
    return stats


def _sanitize_json(obj: Any) -> Any:
    """Replace non-finite floats with null. See https://www.rfc-editor.org/rfc/rfc8259#section-6."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def atomic_write_json(path: Path | str, payload: dict[str, Any]) -> None:
    """Write strict JSON to a sibling file before replacing this run's result.

    Use one writer per path. Closing before replacement protects the previous
    document if serialization fails. It cannot guarantee durability on power loss.
    LF line endings match .gitattributes even when Windows is the writer.
    https://docs.python.org/3/library/functions.html#open
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(_sanitize_json(payload), f, indent=2, sort_keys=False, allow_nan=False)
    # https://docs.python.org/3/library/pathlib.html#pathlib.Path.replace
    tmp.replace(target)


def append_jsonl(path: Path | str, record: dict[str, Any]) -> None:
    """Append one strict RFC-8259 JSON record as a single line for real-time dashboard streaming.

    Global context:
        The FastAPI live dashboard tails `logs/<run_id>_metrics.jsonl` to plot loss, AUC,
        R50, R30, VRAM, and live sample predictions without locking training.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(_sanitize_json(record), allow_nan=False) + "\n")
        f.flush()
