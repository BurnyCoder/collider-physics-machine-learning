"""Compute and persist exact paired stratified bootstrap comparisons into `results/_paired_comparisons.json`.

Global context:
    Eliminates hand-typed paired bootstrap statistics in `paper/main.tex` and `README.md`
    (Review Pass 6 M4). Reads frozen `predictions.npz` artifacts from `CHECKPOINT_DIR`,
    verifies bit-identical test target arrays, and runs the fast tie-exact vectorized
    `stratified_bootstrap_binary(B=2000, seed=42)`.

Usage:
    uv run python scripts/compute_paired_bootstraps.py
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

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
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _load(run_id: str) -> tuple[np.ndarray, np.ndarray] | None:
        if run_id in cache:
            return cache[run_id]
        path = ckpt_root / run_id / "predictions.npz"
        if not path.exists():
            return None
        data = np.load(path)
        cache[run_id] = (data["test_targets"], data["test_logits"])
        return cache[run_id]

    t0 = time.time()
    for key, (ra, rb) in DEFAULT_PAIRS.items():
        pa, pb = _load(ra), _load(rb)
        if pa is None or pb is None:
            continue
        ya, la = pa
        yb, lb = pb
        if not np.array_equal(ya, yb):
            raise ValueError(f"Mismatched test targets between {ra} and {rb}")
        t1 = time.time()
        res = stratified_bootstrap_binary(ya, la, lb, n_bootstrap=n_bootstrap, seed=seed)
        dt = time.time() - t1
        pd = res["paired_diff_a_minus_b"]
        out["pairs"][key] = {"run_a": ra, "run_b": rb, "paired_diff_a_minus_b": pd}
        auc = pd["roc_auc"]
        r50 = pd["r50"]
        print(
            f"{key} ({dt:.1f}s): dAUC={auc['mean']:+.6f} [{auc['ci95_low']:+.6f}, {auc['ci95_high']:+.6f}] "
            f"z={auc['mean'] / auc['std']:.2f} | dR50={r50['mean']:+.2f} [{r50['ci95_low']:+.2f}, {r50['ci95_high']:+.2f}] "
            f"P={r50['p_gt_zero']:.4f}"
        )

    atomic_write_json(Path("results/_paired_comparisons.json"), out)
    print(f"Saved {len(out['pairs'])} paired comparisons in {time.time() - t0:.1f}s -> results/_paired_comparisons.json")


if __name__ == "__main__":
    main()
