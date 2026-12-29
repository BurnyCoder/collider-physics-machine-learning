"""Extract only logged progress from the interrupted coupling-only fit, without a model."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RECIPE = "configs/t1_a3_reg_no_lund_bias.yaml"
FOLLOWUP = "t1_a3_reg_followup_s42"  # Run-ID addendum in reports/reviews/full-ablation-plan.md.


def snapshot(folder: Path, *, followup: bool = False) -> dict:
    """Keep training and completed validation endpoints separate, even at a scheduled check."""
    config = yaml.safe_load((ROOT / RECIPE).read_bytes())
    run = FOLLOWUP if followup else config["run_id"]
    path = folder / f"{run}_metrics.jsonl"
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    # The trainer writes separate training and validation rows at the same step.
    # See src/collider_ml/training/trainer.py and reports/reviews/full-ablation-plan.md.
    training = [r for r in rows if "loss_total" in r]
    validation = [r for r in rows if "val_roc_auc" in r]
    steps = [r["step"] for r in training]
    if not steps or steps[0] <= 0 or steps != sorted(set(steps)) or steps[-1] >= config["training"]["max_steps"]:
        raise ValueError("Expected a single, incomplete training trajectory")
    last = training[-1]
    checks = [r["step"] for r in validation]
    if checks != sorted(set(checks)) or any(s <= 0 or s > steps[-1] for s in checks):
        raise ValueError("Invalid validation chronology")
    return {
        "run_id": run,
        "recipe": RECIPE,
        "log": path.name,
        "log_sha256": hashlib.sha256(raw).hexdigest(),
        "last_training_step": last["step"],
        "last_validation_step": checks[-1] if checks else None,
        "training_endpoint": {k: last[k] for k in ("timestamp", "step", "epoch", "elapsed_sec")},
        "validation": [
            {k: r[k] for k in ("timestamp", "step", "val_n", "val_roc_auc", "val_loss")}
            for r in validation
        ],
    }


if __name__ == "__main__":
    # Print to stdout so verification never changes a published measurement.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--followup", action="store_true", help="Read the separate December 28 log")
    args = parser.parse_args()
    print(json.dumps(snapshot(args.folder, followup=args.followup), indent=2, allow_nan=False))
