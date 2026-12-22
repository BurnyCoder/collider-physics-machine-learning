"""Replay binary metrics and uncertainty without running a model.

The manifest pins otherwise anonymous legacy archives. It is an audit-time
commitment, not a contemporaneous proof that weights generated these logits.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import spearmanr

from collider_ml.evaluation.diagnostics import compute_mass_sculpting_audit
from collider_ml.evaluation.evidence import (
    binary_scores,
    bootstrap,
    digest,
    independent_metrics,
    interval,
)
from collider_ml.utils import atomic_write_json

ROOT = Path(__file__).resolve().parents[1] / "results"
FROZEN = ROOT / "frozen"
MAIN = "t1_m2_c3_top_muon_reg_s42"
COMPARATORS = ("t1_b2_c2_matched_muon_reg_s42", "t1_b1_top_muon_reg_s42", "t1_m2_c2_top_muon_s42")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_archive(name, sha):
    path = FROZEN / f"{name}.npz"
    if digest(path) != sha:
        raise ValueError(f"{name}: mismatched archive")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def fitted_temperature(y, z):
    """Independently optimize inverse temperature on the validation rows."""
    signed = np.where(y, -z, z)
    opt = minimize_scalar(
        lambda t: np.logaddexp(0, signed * t).mean(),
        method="bounded",
        bounds=(0.001, 1000),
        options={"xatol": 1e-10},
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    return float(1 / opt.x)


def max_error(reference, observed):
    """Maximum absolute difference over the intersection of corresponding numeric fields."""
    errors = []
    for k in observed.keys() & reference.keys():
        if isinstance(reference[k], dict):
            errors.append(max_error(reference[k], observed[k]))
        elif isinstance(reference[k], (int, float)):
            errors.append(abs(observed[k] - reference[k]))
    if not errors or not np.isfinite(errors).all():
        raise ValueError("Missing or non-finite fields in comparison")
    return max(errors)


def verify_run(run_id, meta, panel):
    """Verify every prediction row's target, scored endpoints and every saved example."""
    r = read(ROOT / f"{run_id}.json")
    if (r["run_id"], r["dataset"], r["best_step"]) != (run_id, meta["dataset"], meta["best_step"]):
        raise ValueError(f"{run_id}: unexpected metadata")
    data = checked_archive(run_id, meta["sha256"])
    yv, y = data["val_targets"], data["test_targets"]
    zv, z = (binary_scores(data[f"{s}_logits"]) for s in ("val", "test"))
    np.testing.assert_array_equal(yv, panel["val_y"])
    np.testing.assert_array_equal(y, panel["test_y"])
    t = r["test_metrics"]["val_temperature"]
    full = independent_metrics(y, z, t)
    val = independent_metrics(yv, zv, 1)
    errors = {
        "val": max_error(r["val_metrics"], val),
        "test": max_error(r["test_metrics"], full),
    }
    source = np.arange(len(y))
    permuted = r["config"]["data"].get("shuffle_test_features", False)
    if permuted:
        source = np.random.default_rng(r["config"]["data"]["control_seed"]).permutation(source)
    mass = panel["test_mass"][source]
    for sample in r["samples"]:
        i = sample["index"]
        if (
            sample["true_label"] != y[i]
            or abs(mass[i] - sample["jet_mass"]) > 0.006
            or sample["multiplicity"] != min(panel["test_length"][source[i]], 128)
        ):
            raise ValueError(f"{run_id}: mismatched example {i}")
        np.testing.assert_allclose(sample["probabilities"], [expit(-z[i]), expit(z[i])], atol=6e-6)
    train_free = ~panel["test_train"]
    if r["test_metrics_dedup"]:
        # C1b originally excluded unpermuted indices. Reproduce that first.
        errors["old_train_exclusion"] = max_error(
            r["test_metrics_dedup"], independent_metrics(y[train_free], z[train_free], t)
        )
    if max(errors.values()) > 1e-8:
        raise ValueError(f"{run_id}: endpoint mismatch: {errors}")
    test_keep = panel["test_keep"][source]
    vk = panel["val_keep"]
    t_check = fitted_temperature(yv, zv)
    t_filtered = fitted_temperature(yv[vk], zv[vk])
    filtered = independent_metrics(y[test_keep], z[test_keep], t_filtered)
    qg = meta["dataset"] == "qg_exp"
    settings = dict(mass_window=(25, 55), jsd_range=(0, 140)) if qg else {}
    audit = compute_mass_sculpting_audit(y, z, mass, **settings)
    errors["mass"] = max_error(r["mass_sculpting"], audit)
    out = {
        "dataset": meta["dataset"],
        "best_step": r["best_step"],
        "max_abs_errors": errors,
        "examples_checked": len(r["samples"]),
        "full": full,
        "filtered": filtered,
        "filtered_n": int(test_keep.sum()),
        "full_n": len(y),
        "refit_temperature": t_check,
        "mass": audit,
        "test_log_odds_sd": float(z.std()),
        "range_p1": [float(expit(z.min())), float(expit(z.max()))],
        "score_mass_spearman": float(spearmanr(mass, z).statistic),
        "score_length_spearman": float(spearmanr(panel["test_length"][source], z).statistic),
        "false_positives": {k: int(round((y == 0).sum() / full[k])) for k in ("r30", "r50")},
    }
    if permuted:
        mask = train_free[source]
        out["corrected_train_exclusion"] = independent_metrics(y[mask], z[mask], t)
        base = np.load(FROZEN / (meta["source_checkpoint"] + ".npz"), allow_pickle=False)
        out["source_log_odds_correlation"] = float(
            np.corrcoef(z, binary_scores(base["test_logits"])[source])[0, 1]
        )
    print(f"{run_id} errors={errors} independent T={t_check:g} archived T={t:g}", flush=True)
    return out, y, z, test_keep


def analyze_run(args):
    run_id, meta, panel = args
    out, y, z, keep = verify_run(run_id, meta, panel)
    archived = read(ROOT / f"{run_id}.json")["bootstrap"]
    draws = {}
    for key, mask in (("full", np.ones(len(y), dtype=bool)), ("filtered", keep)):
        if key == "filtered" and run_id not in (MAIN, *COMPARATORS):
            continue
        repeats = int(archived["n_bootstrap"])
        draws[key] = bootstrap(y[mask], z[mask], out[key]["val_temperature"], repeats)
        out[key + "_intervals"] = {k: interval(out[key][k], v) for k, v in draws[key].items()}
    out["max_abs_errors"]["bootstrap"] = max_error(archived["model_a"], out["full_intervals"])
    out["replicates"] = repeats
    return run_id, out, draws, keep


def main():
    manifest = read(FROZEN / "manifest.json")
    splits = read(ROOT / "_split_audit.json")
    panels = {k: checked_archive(k, v["panel_sha256"]) for k, v in splits.items()}
    runs, draws, masks = {}, {}, {}
    # Repeated RNG streams are identical because every compared model uses the same rows.
    with ThreadPoolExecutor(max_workers=3) as pool:
        for name, result, values, keep in pool.map(
            analyze_run, [(k, v, panels[v["dataset"]]) for k, v in manifest.items()]
        ):
            runs[name], draws[name], masks[name] = result, values, keep
    previous = {
        p["run_b"]: p
        for p in read(ROOT / "_paired_comparisons.json")["pairs"].values()
        if p["run_a"] == MAIN
    }
    pairs = {}
    for b in COMPARATORS:
        np.testing.assert_array_equal(masks[MAIN], masks[b])
        if (
            runs[MAIN]["dataset"] != runs[b]["dataset"]
            or runs[MAIN]["replicates"] != runs[b]["replicates"]
        ):
            raise ValueError("Incompatible bootstrap samples")
        pair = {}
        for group in ("full", "filtered"):
            pair[group] = {
                k: interval(runs[MAIN][group][k] - runs[b][group][k], a - draws[b][group][k])
                for k, a in draws[MAIN][group].items()
            }
        pair["archived_ci_max_abs_error"] = max_error(
            previous[b]["paired_diff_a_minus_b"], pair["full"]
        )
        pairs[b] = pair
    atomic_write_json(
        ROOT / "_score_audit.json",
        {
            "reference": MAIN,
            "seed": 42,
            "runs": runs,
            "pairs": pairs,
        },
    )


if __name__ == "__main__":
    main()
