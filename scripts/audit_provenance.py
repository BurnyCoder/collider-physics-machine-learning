"""Trace checkpoint decisions, local telemetry and Hub model files without inference.

The local optimizer checkpoints include Python RNG objects. Load only trusted
files written by this project. Downloaded state dictionaries use weights_only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
import yaml
from huggingface_hub import HfApi, hf_hub_download

from collider_ml.evaluation.evidence import digest
from collider_ml.utils import atomic_write_json, load_project_env

ROOT = Path("results")
FROZEN = ROOT / "frozen"
COLLECTION = "BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb"


def checkpoint(directory, name):
    """Only the project's own trusted checkpoints include optimizer and RNG state."""
    obj = torch.load(directory / (name + ".pt"), map_location="cpu", weights_only=False)
    if obj["run_id"] != directory.name:
        raise ValueError(f"{name}: mismatched training run")
    return obj


def check_release(run, best, revision, api):
    """Check weight values, names, configuration, metrics and examples at a pinned revision."""
    repo = "BurnyCoder/collider-ml-" + run.replace("_", "-")
    rev = revision or api.model_info(repo).sha

    def download(name):
        return Path(
            hf_hub_download(repo, filename=name, revision=rev, local_dir=Path("tmp/hf") / run)
        )

    result = json.loads((ROOT / f"{run}.json").read_text(encoding="utf-8"))
    path = download("model_weights.pt")
    remote = torch.load(path, map_location="cpu", weights_only=True)
    torch.testing.assert_close(best["model_state"], remote, rtol=0, atol=0)
    if (
        json.loads(download("metrics.json").read_text(encoding="utf-8")) != result
        or yaml.safe_load(download("config.yaml").read_text(encoding="utf-8")) != result["config"]
        or json.loads(download("example_outputs.json").read_text(encoding="utf-8"))
        != result["samples"]
        or best["global_step"] != result["best_step"]
    ):
        raise ValueError(f"Mismatch in release {repo}")
    return {"repo": repo, "revision": rev, "tensors": len(remote), "weights_sha256": digest(path)}


def auxiliary_steps(checkpoint):
    """Detect differing AdamW step counts within any Muon auxiliary parameter group."""
    optimizer = checkpoint["optimizer_state"]
    groups = []
    for group in optimizer["param_groups"]:
        if group.get("use_muon") is not False:
            continue
        steps = [int(optimizer["state"].get(i, {}).get("step", 0)) for i in group["params"]]
        groups.append({"parameters": len(steps), "distinct_steps": sorted(set(steps))})
    return groups


def main():
    """Publish compact telemetry and checkpoint provenance for the original study only."""
    env = load_project_env()
    archive = ROOT / "_provenance.json"
    previous = json.loads(archive.read_text()) if archive.exists() else {}
    api = HfApi()
    ids = {x.item_id for x in api.get_collection(COLLECTION).items}
    runs = {
        e["source_checkpoint"] for e in json.loads((FROZEN / "manifest.json").read_text()).values()
    }
    records = {}
    for run in sorted(runs | {"t1_b5a_qg_exp_muon_reg_s42", "t1_m1_top_s42"}):
        logs = Path(env["LOGS_DIR"])
        directory = Path(env["CHECKPOINT_DIR"]) / run
        best = checkpoint(directory, "best")
        latest = checkpoint(directory, "latest")
        metrics = logs / f"{run}_metrics.jsonl"
        events = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
        val = [
            {k: v for k, v in e.items() if k.startswith("val_") or k == "step"}
            for e in events
            if "val_roc_auc" in e
        ]
        winner = max(val, key=lambda e: e["val_roc_auc"])
        if (
            winner["step"] != best["global_step"]
            or abs(winner["val_roc_auc"] - best["best_val_score"]) > 1e-6
            or best["best_val_score"] != latest["best_val_score"]
        ):
            raise ValueError(f"Checkpoint selection disagrees with log for {run}")
        log = "\n".join(f.read_text(encoding="utf-8") for f in sorted(logs.glob(f"{run}_*.log")))
        row = {
            "auxiliary_adamw": {"best": auxiliary_steps(best), "latest": auxiliary_steps(latest)},
            "validation": val,
            "best_step": winner["step"],
            # The legacy checkpoint lacked a training-recipe digest. Bind its exact bytes
            # now that both the logged selection and (when released) tensors are checked.
            "best_checkpoint_sha256": digest(directory / "best.pt"),
            "latest_step": latest["global_step"],
            "last_log_step": events[-1]["step"],
            "telemetry_sha256": digest(metrics),
            "resumed_at": [int(v) for v in re.findall(r"Resumed cleanly at step=(\d+)", log)],
            "peak_allocated_gib": max(e["vram_peak_gb"] for e in events),
            "max_sampled_reserved_gib": max(e["vram_reserved_gb"] for e in events),
            "max_sampled_system_ram_gib": max(e["ram_used_gb"] for e in events),
            "mean_sampled_cpu_percent": sum(e["cpu_percent"] for e in events) / len(events),
            "training": [
                [e["step"], e["loss_total"], e["lr"]] for e in events if "loss_total" in e
            ],
        }
        if run in runs:
            row["release"] = check_release(
                run, best, previous.get(run, {}).get("release", {}).get("revision"), api
            )
            if row["release"]["repo"] not in ids:
                raise ValueError("Missing collection item")
        print(run, winner["step"], latest["global_step"], row["resumed_at"], flush=True)
        records[run] = row
    atomic_write_json(archive, records)


if __name__ == "__main__":
    main()
