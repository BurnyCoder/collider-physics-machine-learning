"""Compute and persist exact paired stratified bootstrap comparisons into `results/_paired_comparisons.json`.

Global context:
    Eliminates hand-typed paired bootstrap statistics in `paper/main.tex` and `README.md`
    Reads pinned predictions from results/frozen or verifies the new output's
    digest, ordered inputs and test indices before running the vectorized
    `stratified_bootstrap_binary(B=2000, seed=42)`.

Usage:
    uv run python scripts/compute_paired_bootstraps.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from collider_ml.evaluation.evidence import check_indices, digest
from collider_ml.evaluation.metrics import stratified_bootstrap_binary
from collider_ml.utils import atomic_write_json, load_project_env

DEFAULT_PAIRS: dict[str, tuple[str, str]] = {
    "t1_m2v3_vs_t1_b2_muon_reg": ("t1_m2_c3_top_muon_reg_s42", "t1_b2_c2_matched_muon_reg_s42"),
    "t1_m2v3_vs_t1_b1_muon_reg": ("t1_m2_c3_top_muon_reg_s42", "t1_b1_top_muon_reg_s42"),
    "t1_m2v3_vs_t1_m2v2": ("t1_m2_c3_top_muon_reg_s42", "t1_m2_c2_top_muon_s42"),
    "t1_m4a_vs_t1_b5a_qg_exp": ("t1_m4a_qg_exp_muon_reg_s42", "t1_b5a_qg_exp_muon_reg_s42"),
}


def main(n_bootstrap: int = 2000, seed: int = 42) -> None:
    env = load_project_env()
    ckpt_root = Path(env["CHECKPOINT_DIR"])
    out: dict[str, Any] = {"n_bootstrap": n_bootstrap, "seed": seed, "pairs": {}}
    root = Path(env["RESULTS_DIR"])
    frozen = root / "frozen"
    manifest_path = frozen / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    cache: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}

    def _load(run_id: str) -> tuple[np.ndarray, np.ndarray, str] | None:
        if run_id in cache:
            return cache[run_id]
        result = root / f"{run_id}.json"
        if not result.exists():
            return None
        metadata = json.loads(result.read_text(encoding="utf-8"))
        if metadata["run_id"] != run_id or metadata["config"]["data"].get("shuffle_test_features"):
            raise ValueError(f"{run_id}: incompatible run or shuffled features")
        if run_id in manifest:
            path = frozen / f"{run_id}.npz"
            expected = manifest[run_id]["sha256"]
            panel = manifest[run_id]["test_panel_sha256"]
        else:
            path = ckpt_root / run_id / "predictions.npz"
            expected = metadata["provenance"]["predictions_sha256"]
            panel = metadata["provenance"]["test_panel_sha256"]
        if digest(path) != expected:
            raise ValueError(f"{run_id}: prediction digest mismatch")
        with np.load(path, allow_pickle=False) as data:
            if run_id not in manifest:
                check_indices(data["test_indices"], len(data["test_targets"]))
                if data["test_panel_sha256"].item() != panel or data["run_id"].item() != run_id:
                    raise ValueError(f"{run_id}: wrong panel or run")
            cache[run_id] = (data["test_targets"], data["test_logits"], panel)
        return cache[run_id]

    t0 = time.time()
    for key, (ra, rb) in DEFAULT_PAIRS.items():
        pa, pb = _load(ra), _load(rb)
        if pa is None or pb is None:
            continue
        ya, la, panel_a = pa
        yb, lb, panel_b = pb
        if panel_a != panel_b or not np.array_equal(ya, yb):
            raise ValueError(f"Unverified test pairing between {ra} and {rb}. Align source identities first.")
        t1 = time.time()
        res = stratified_bootstrap_binary(ya, la, lb, n_bootstrap=n_bootstrap, seed=seed)
        dt = time.time() - t1
        pd = res["paired_diff_a_minus_b"]
        out["pairs"][key] = {"run_a": ra, "run_b": rb, "paired_diff_a_minus_b": pd}
        auc = pd["roc_auc"]
        r50 = pd["r50"]
        print(
            f"{key} ({dt:.1f}s): dAUC={auc['mean']:+.6f} [{auc['ci95_low']:+.6f}, {auc['ci95_high']:+.6f}] "
            f"| bootstrap mean dR50={r50['mean']:+.2f} [{r50['ci95_low']:+.2f}, {r50['ci95_high']:+.2f}] "
            f"fraction positive={r50['p_gt_zero']:.4f}"
        )

    target = root / "_paired_comparisons.json"
    if not out["pairs"] or (target.exists() and not set(json.loads(target.read_text())["pairs"]) <= out["pairs"].keys()):
        raise ValueError("No complete replay. Existing paired results will be preserved.")
    atomic_write_json(target, out)
    print(f"Saved {len(out['pairs'])} paired comparisons in {time.time() - t0:.1f}s -> results/_paired_comparisons.json")


if __name__ == "__main__":
    main()
