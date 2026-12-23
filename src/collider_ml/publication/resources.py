"""Independent short-window device readings and CPU/RAM samples with coverage checks.

See scripts/sample_resources.py for units and reports/experiments/resource-use.md
for the distinction between observing a process and observing a whole machine.
"""

import gzip
import json
import math
from datetime import datetime, timedelta
from statistics import fmean, median

PERCENT = ("host_cpu", "process_cpu", "gpu")
MEMORY = ("host_ram_bytes", "rss_bytes", "used_bytes")
COLUMNS = {"utc", "elapsed", "logical_cpus", *PERCENT, *MEMORY}


def timestamp(value):
    """Treat dates without a UTC offset as ambiguous."""
    if not isinstance(value, str):
        raise ValueError("Missing UTC date")
    t = datetime.fromisoformat(value)
    if t.utcoffset() != timedelta(0) or t.microsecond:
        raise ValueError("Expected whole UTC seconds")
    return t


def summarize(rows):
    """Use unweighted observed readings. Never fill gaps or treat idle windows as missing."""
    if not rows:
        raise ValueError("No complete hardware samples")
    gaps = []
    previous = None
    for i, row in enumerate(rows):
        if row.keys() != COLUMNS or any(
            type(row[k]) not in (int, float) or not math.isfinite(row[k]) for k in COLUMNS - {"utc"}
        ):
            raise ValueError("Unexpected telemetry columns or missing readings")
        if (
            row["logical_cpus"] != rows[0]["logical_cpus"] or row["elapsed"] <= 0
            or any(not 0 <= row[k] <= 100 for k in PERCENT)
            or any(row[k] <= 0 for k in MEMORY)
            or type(row["logical_cpus"]) is not int or row["logical_cpus"] < 1
        ):
            raise ValueError("Invalid resource observation")
        clock = timestamp(row["utc"])
        if previous is not None:
            dt = row["elapsed"] - rows[i-1]["elapsed"]
            # The wall clock is truncated to seconds. Elapsed time is monotonic.
            if dt <= 0 or clock <= previous or abs((clock-previous).total_seconds()-dt) > 1.1:
                raise ValueError("Missing order or clock discontinuity")
            gaps.append(dt)
        previous = clock
    result = {
        "start": rows[0]["utc"], "end": rows[-1]["utc"], "cpus": rows[0]["logical_cpus"],
        "count": len(rows), "span": rows[-1]["elapsed"] - rows[0]["elapsed"],
        "max_gap": max(gaps, default=0.),
    }
    for k in (*PERCENT, *MEMORY):
        points = [r[k] / (2**30 if k in MEMORY else 1) for r in rows]
        result[k.replace("_bytes", "_gib")] = {
            "mean": fmean(points), "median": median(points), "max": max(points),
        }
    return result


def read_trace(path):
    """Read through the final gzip checksum and reject any unrecognized payload."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        record = json.load(f)
    if record.keys() != {"run", "samples"} or record["run"] != path.name.removesuffix(".json.gz"):
        raise ValueError("Unexpected observation archive")
    rows = record["samples"]
    summarize(rows)
    return rows


def archive(source, target, *, through=None, after=None):
    """Store only validated scalar observations and reject accidental replacement."""
    rows = [json.loads(line) for line in source.read_bytes().splitlines()]
    summarize(rows)
    if through:
        stop = timestamp(through)
        rows = [r for r in rows if timestamp(r["utc"]) <= stop]
    if after:
        start = timestamp(after)
        rows = [r for r in rows if timestamp(r["utc"]) > start]
    result = summarize(rows)
    record = {"run": target.name.removesuffix(".json.gz"), "samples": rows}
    data = json.dumps(record, separators=(",", ":"), allow_nan=False).encode("utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as f:
        f.write(gzip.compress(data, mtime=0))
    if read_trace(target) != rows:
        raise ValueError("Hardware archive differs from observations")
    return result

def through_validation(history, step):
    """Stop after the fixed validation event, which shares its step with a training row."""
    ends = [i for i, row in enumerate(history) if row["step"] == step and "val_roc_auc" in row]
    if len(ends) != 1 or any(r["step"] > step for r in history[:ends[0]]):
        raise ValueError("Incomplete or out-of-order progress snapshot")
    return history[:ends[0]+1]


def combine(segments):
    """The recovery and its continuation use one observer, distinct from the failed attempt."""
    items = dict(segments)
    if "qg-rest" in items:
        if "qg-start" not in items or "qg-fit" in items:
            raise ValueError("Missing or repeated QG progress records")
        items["qg-fit"] = items.pop("qg-start") + items.pop("qg-rest")
    return {k: summarize(rows) for k, rows in items.items()}


def verified():
    """Join the progress checkpoint and independent measurements by timestamp."""
    from collider_ml.evaluation.qg_followup import PREFIX, STEPS

    from .data import RESULTS, read
    from .usage import sampled_usage

    root = RESULTS / "resources"
    files = sorted(root.glob("*.json.gz"))
    raw = {f.name.removesuffix(".json.gz"): read_trace(f) for f in files}
    usage = combine(raw)
    prefix = read("resources/qg-progress")
    step = STEPS[-1] // 4
    rows = prefix["history"]
    val = [r for r in rows if "val_roc_auc" in r]
    if (
        through_validation(rows, step) != rows
        or [r["step"] for r in val] != [s for s in STEPS if s <= step]
        or any(r["val_n"] != PREFIX for r in val)
        or raw["qg-start"][-1]["utc"] != prefix["cutoff"]
        or datetime.fromisoformat(rows[-1]["timestamp"]) !=
        timestamp(prefix["cutoff"]).replace(tzinfo=None) + timedelta(minutes=prefix["utc_offset_minutes"])
    ):
        raise ValueError("Progress time or validation coverage differs")
    if (RESULTS/"qg_followup/fit.json").exists():
        completed = read("qg_followup/fit")
        if through_validation(completed["history"], step) != rows:
            raise ValueError("Progress records differ from the final fit")
    return {
        "traces": usage, "cutoff": prefix["cutoff"], "through": step, "steps": STEPS[-1],
        "rows": val, "logged": sampled_usage(rows), "regular": summarize(raw["qg-start"]),
        "train": [[r["step"], r["loss_total"]] for r in rows if "loss_total" in r],
        "elapsed": next(r["elapsed_sec"] for r in reversed(rows) if "elapsed_sec" in r),
    }
