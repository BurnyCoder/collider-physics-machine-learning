"""Extract only logged progress from the interrupted coupling-only fit, without a model."""

import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RECIPE = "configs/t1_a3_reg_no_lund_bias.yaml"


def snapshot(folder: Path) -> dict:
    """Keep training and completed validation endpoints separate, even at a scheduled check."""
    config = yaml.safe_load((ROOT / RECIPE).read_bytes())
    run = config["run_id"]
    path = folder / f"{run}_metrics.jsonl"
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    # The trainer writes separate training and validation rows at the same step.
    # See src/collider_ml/training/trainer.py and reports/reviews/full-ablation-plan.md.
    training = [r for r in rows if "loss_total" in r]
    validation = [r for r in rows if "val_roc_auc" in r]
    last = training[-1]
    steps = [r["step"] for r in training]
    if steps != sorted(set(steps)) or steps[-1] >= config["training"]["max_steps"]:
        raise ValueError("Expected the original, incomplete training trajectory")
    return {
        "run_id": run,
        "recipe": RECIPE,
        "log": path.name,
        "log_sha256": hashlib.sha256(raw).hexdigest(),
        "last_training_step": last["step"],
        "last_validation_step": validation[-1]["step"],
        "training_endpoint": {k: last[k] for k in ("timestamp", "step", "epoch", "elapsed_sec")},
        "validation": [
            {k: r[k] for k in ("timestamp", "step", "val_n", "val_roc_auc", "val_loss")}
            for r in validation
        ],
    }


if __name__ == "__main__":
    # Print to stdout so verification never changes a published measurement.
    print(json.dumps(snapshot(Path(sys.argv[1])), indent=2, allow_nan=False))
