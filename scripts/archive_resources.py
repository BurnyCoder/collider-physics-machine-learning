"""Freeze a separate, read-only record of the process observer's actual coverage."""

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

from collider_ml.publication.data import RESULTS
from collider_ml.publication.resources import (
    archive,
    read_trace,
    summarize,
    through_validation,
    timestamp,
)


def progress(path, root):
    """Preserve the complete first quarter of the QG log alongside the matching observer."""
    from collider_ml.evaluation.qg_followup import STEPS

    history = [json.loads(line) for line in path.read_bytes().splitlines()]
    rows = through_validation(history, STEPS[-1] // 4)
    if any(isinstance(v, str) and k not in {"timestamp", "gpu_name", "auc_definition"}
           for r in rows for k, v in r.items()):
        raise ValueError("Unexpected text in the progress snapshot")
    cutoff = read_trace(root/"qg-start.json.gz")[-1]["utc"]
    local = datetime.fromisoformat(rows[-1]["timestamp"])
    offset = (local - timestamp(cutoff).replace(tzinfo=None)).total_seconds() / 60
    if offset % 15 or abs(offset) > 14*60:
        raise ValueError("Check logger and observer clocks")
    with (root/"qg-progress.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump({"cutoff": cutoff, "utc_offset_minutes": int(offset), "history": rows},
                  f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    return {"rows": len(rows), "end": cutoff}


def freeze(tag, path, through=None):
    """Use one append-only time partition for the in-progress Pythia fit."""
    root = RESULTS / "resources"
    if not tag.isascii() or not tag.replace("-", "").isalnum() or len(tag) > 24:
        raise ValueError("Invalid resource tag")
    if (tag == "qg-start") != bool(through):
        raise ValueError("Only qg-start needs a UTC cutoff")
    if tag == "qg-progress":
        return progress(path, root)
    after = None
    if tag == "qg-rest":
        # A resumed observer has a different elapsed-time origin. Report such a
        # segment separately instead of splicing in a new observation clock.
        early = read_trace(root/"qg-start.json.gz")
        after = summarize(early)["end"]
        with path.open(encoding="utf-8") as source:
            if [json.loads(next(source)) for _ in early] != early:
                raise ValueError("The training observations start differently")
    return archive(path, root/f"{tag}.json.gz", through=through, after=after)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("path", type=Path)
    parser.add_argument("--through", help="Last included UTC second for qg-start")
    args = parser.parse_args()
    logging.info("Verified %s observations %s", args.tag, freeze(args.tag, args.path, args.through))
