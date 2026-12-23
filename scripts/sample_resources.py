"""Observe the training process, host and first physical GPU independently of the optimizer.

References https://psutil.readthedocs.io/stable/index.html and
https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html
"""
import argparse
import json
import logging
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import psutil
import pynvml as nv


def observe(pid, out):
    """Stop when the original process exits. Never modify it or query its inputs."""
    process = psutil.Process(pid)
    nv.nvmlInit()
    try:
        # The study machine has one physical NVIDIA GPU. Indexing uses NVML order.
        handle = nv.nvmlDeviceGetHandleByIndex(0)
        cpus = psutil.cpu_count()
        with out.open("x", encoding="utf-8", newline="\n") as f:
            start = time.monotonic()
            # First calls have no preceding window. Discard both before the first sample.
            psutil.cpu_percent()
            process.cpu_percent()
            while process.is_running():
                time.sleep(2)
                if not process.is_running():
                    return
                try:
                    row = {
                        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
                        "elapsed": round(time.monotonic() - start, 3),
                        "logical_cpus": cpus,
                        "host_cpu": psutil.cpu_percent(),
                        "process_cpu": process.cpu_percent() / cpus,
                        "host_ram_bytes": psutil.virtual_memory().used,
                        "rss_bytes": process.memory_info().rss,
                        "gpu": nv.nvmlDeviceGetUtilizationRates(handle).gpu,
                        "used_bytes": nv.nvmlDeviceGetMemoryInfo(handle).used,
                    }
                except psutil.NoSuchProcess:
                    return
                f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
    finally:
        nv.nvmlShutdown()


def worker_pid(launched, script):
    """Resolve the Python worker when a Windows virtual environment uses a redirector."""
    if sys.platform != "win32":
        return launched.pid
    # CPython's Windows launcher waits on the actual interpreter and relays its exit code.
    # https://github.com/python/cpython/blob/v3.12.13/PC/launcher.c#L810-L817
    # https://psutil.readthedocs.io/stable/#psutil.Process.children
    parent = psutil.Process(launched.pid)
    interpreter = Path(psutil.Process().exe())
    if interpreter.samefile(parent.exe()):
        return parent.pid
    # Never choose the largest process or a Python process from another run.
    deadline = time.monotonic() + 5
    while launched.poll() is None and time.monotonic() < deadline:
        for worker in parent.children():
            if interpreter.samefile(worker.exe()) and worker.cmdline()[1:] == list(script):
                return worker.pid
        time.sleep(.025)
    raise TimeoutError("No matching worker found. Omit process measurements for this invocation.")


def run(out, script):
    """Keep the original Python interpreter and exit code. Observation is optional."""
    if out.exists():
        raise FileExistsError(out)
    # https://docs.python.org/3/library/subprocess.html#popen-constructor
    # Inherit stdout and stderr so live logs can be captured without blocking.
    with subprocess.Popen([sys.executable, *script]) as child:
        try:
            observe(worker_pid(child, script), out)
        except (OSError, psutil.Error, nv.NVMLError):
            logging.exception("Observation interrupted. Waiting for the study command.")
        return child.wait()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pid", type=int, help="Observe an existing process")
    source.add_argument("--run", nargs=argparse.REMAINDER, help="Run a Python script with observation")
    parser.add_argument("--out", type=Path, required=True, help="New local JSONL file")
    args = parser.parse_args()
    if args.run is not None:
        if not args.run:
            parser.error("--run requires a Python script")
        sys.exit(run(args.out, args.run))
    observe(args.pid, args.out)
