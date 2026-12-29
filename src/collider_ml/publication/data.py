"""Validate and join the frozen evidence before writing any public summaries."""

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from collider_ml.evaluation.evidence import independent_metrics

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
REPO = "https://github.com/BurnyCoder/collider-physics-machine-learning"
OLD = f"{REPO}/blob/cdb1a05009f576a76329119a3a9cc2b0f3570338"
PAGE = "https://burnycoder.github.io/collider-physics-machine-learning/"
HUB = "https://huggingface.co/"
COLLECTION = (
    HUB + "collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb"
)
# Keep the study cohort explicit. A new experiment needs an audited record and a declared role.
COHORT = {
    "M2v3": ("t1_m2_c3_top_muon_reg_s42", "Coupled GLU + smooth pair bias", "main"),
    "B2": ("t1_b2_c2_matched_muon_reg_s42", "Wider L-GATr-slim", "baseline"),
    "B1": ("t1_b1_top_muon_reg_s42", "L-GATr-slim", "baseline"),
    "M2v2": ("t1_m2_c2_top_muon_s42", "Coupled GLU + hard pair floor", "earlier"),
    "C2": ("t1_c2_top_pfn_s42", "Local PFN", "baseline"),
    "C1a": ("t1_c1a_top_shuffled_s42", "Shuffled training labels", "control"),
    "C1b": ("t1_c1b_top_featshuffle_s42", "Permuted M2v2 inputs", "control"),
    "M4a": ("t1_m4a_qg_exp_muon_reg_s42", "QG with particle ID", "separate task"),
}
PAUSED = {"M1": "t1_m1_top_s42", "B5a": "t1_b5a_qg_exp_muon_reg_s42"}
METRICS = {
    "accuracy": "Accuracy",
    "roc_auc": "AUC",
    "nll": "NLL",
    "nll_temp_scaled": "NLL(T)",
    "r50": "R50",
    "r30": "R30",
}
DATASETS = {"top": "Top", "qg_exp": "QG"}


def read(name: str):
    """Use only the committed results path, even if a workstation has additional runs."""
    return json.loads((RESULTS / f"{name}.json").read_bytes())


def write(path: Path, text: str):
    """Avoid platform-dependent output and leave unchanged files untouched."""
    data = (text.rstrip() + "\n").encode()
    if not path.exists() or path.read_bytes() != data:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def publish_site(study: dict, folder: Path = ROOT / "site"):
    """Keep the explorer and its download link on the same release after a refresh."""
    # Give new data and each new renderer a fresh cache key, even within a CDN TTL.
    # https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Caching#cache_busting
    data = json.dumps(study, ensure_ascii=False, allow_nan=False, indent=2)
    assets = ("style.css", "explorer.js", "data.json")
    key = hashlib.sha256(data.encode())
    for name in assets[:2]:
        key.update((folder / name).read_bytes())
    index = folder / "index.html"
    html = index.read_text(encoding="utf-8")
    for name in assets:
        pattern = rf'"{re.escape(name)}(?:\?v=[0-9a-f]+)?"'
        html, n = re.subn(pattern, f'"{name}?v={key.hexdigest()[:20]}"', html)
        if n != 1:
            raise ValueError(f"Expected one explorer asset link to {name}, found {n}")
    write(folder / "data.json", data)
    write(index, html)


def block(name: str, content: str) -> str:
    """Visible Markdown between paired comments can be updated without editing prose."""
    return f"<!-- BEGIN {name} -->\n{content.strip()}\n<!-- END {name} -->"


def update(path: Path, sections: dict[str, str]):
    """Reject ambiguous boundaries instead of deleting a paragraph or visualization."""
    text = path.read_text(encoding="utf-8")
    for name, value in sections.items():
        start, _, stop = block(name, "").splitlines()
        if text.count(start) != 1 or text.count(stop) != 1 or text.index(start) >= text.index(stop):
            raise ValueError(f"{path} requires exactly one paired block for {name}")
        left, middle = text.split(start)
        inside, right = middle.split(stop)
        if "<!-- BEGIN" in inside:
            raise ValueError(f"Nested blocks in {path}")
        text = left + block(name, value) + right
    write(path, text)


def load_study() -> dict:
    """Cross-check identities, panel bindings and contrasts, keeping raw files immutable."""
    from collider_ml.evaluation.direct import verified as verified_direct
    from collider_ml.evaluation.overlap_records import verified as verified_overlap
    from collider_ml.evaluation.paired_probes import verified as verified_readouts
    from collider_ml.evaluation.source_records import verified as verified_source
    from collider_ml.publication.resources import verified as verified_resources

    from .ablations import verified_ablations
    from .attribution import CREDIT, ROLES, comparisons
    from .control_reports import verified_controls
    from .early import verified as verified_early
    from .exposure import verified as verified_exposure
    from .precision import verified_precision
    from .probes import checked_probes
    from .qg import verified as verified_qg
    from .rank_report import verified as verified_ranks
    from .replay import verified_replays
    from .sensitivity import verified_inputs
    from .verification import verify

    meta, scores = read("frozen/manifest"), read("_score_audit")
    splits, logs = read("_split_audit"), read("_provenance")
    refs = read("_literature")
    names = {value[0]: key for key, value in COHORT.items()}
    if (
        names[scores["reference"]] != "M2v3"
        or set(scores["runs"]) != set(names)
        or set(meta) != set(names)
    ):
        raise ValueError("Audit and release cohorts differ")
    for ds, evidence in splits.items():
        if (
            hashlib.sha256((RESULTS / f"frozen/{ds}.npz").read_bytes()).hexdigest()
            != evidence["panel_sha256"]
        ):
            raise ValueError(f"Unexpected split mask or mass data for {ds}")
    input_ids = {}
    runs = {}
    for key, (run_id, label, role) in COHORT.items():
        raw, row, frozen = read(run_id), scores["runs"][run_id], meta[run_id]
        ds = row["dataset"]
        history = logs[frozen["source_checkpoint"]]
        # The input identity hashes CSR content. The panel file hash covers only derived
        # labels, masks and masses. They are intentionally different digests.
        if key != "C1b":
            identifier = frozen["test_panel_sha256"]
            if len(identifier) != 64 or input_ids.setdefault(ds, identifier) != identifier:
                raise ValueError(f"Inconsistent test inputs for {run_id}")
        if (
            raw["run_id"] != run_id
            or raw["config"]["run_id"] != run_id
            or raw["dataset"] != ds
            or frozen["dataset"] != ds
            or row["best_step"] != frozen["best_step"]
            or history["best_step"] != row["best_step"]
            or raw["best_step"] != row["best_step"]
            or hashlib.sha256((RESULTS / f"frozen/{run_id}.npz").read_bytes()).hexdigest()
            != frozen["sha256"]
            or row["full_n"] != sum(splits[ds]["splits"]["test"]["class_counts"])
            or row["filtered_n"] != splits[ds]["rounded"]["test_retained"]
        ):
            raise ValueError(f"Unmatched evidence for {run_id}")
        for metric, value in row["full"].items():
            if not math.isclose(value, raw["test_metrics"][metric], abs_tol=1e-10):
                raise ValueError(f"Raw score disagrees with replay for {run_id} {metric}")
        # Recompute the winning validation prefix from logits. A figure caption in
        # the earlier release incorrectly used the short control's validation size.
        prefix = None
        if key != "C1b":
            training = raw["config"]["training"]
            prefix = training["eval_batch_size"] * training["max_val_batches"]
            with np.load(RESULTS / f"frozen/{run_id}.npz", allow_pickle=False) as archive:
                result = independent_metrics(
                    archive["val_targets"][:prefix], archive["val_logits"][:prefix], 1.0
                )
            best = max(history["validation"], key=lambda event: event["val_roc_auc"])
            if (
                best["step"] != row["best_step"]
                or abs(best["val_roc_auc"] - result["roc_auc"]) > 1e-6
            ):
                raise ValueError(f"Validation prefix disagrees with training log for {run_id}")
        # A feature-shuffled control reuses weights. Its old mass and train-exclusion
        # fields indexed the wrong jet. All public consumers use the aligned replay.
        excluded = row.get("corrected_train_exclusion", raw["test_metrics_dedup"])
        # QG saved no exclusion scores because it had no train matches. With the
        # original temperature the unchanged panel has exactly its full scores.
        if not excluded and splits[ds]["rounded"]["train_test"] == 0:
            excluded = row["full"]
        if any(not math.isfinite(excluded[m]) for m in METRICS):
            raise ValueError(f"Unverified exclusion panel for {run_id}")
        runs[key] = {
            **row,
            "prefix": prefix,
            "id": run_id,
            "label": label,
            "role": role,
            "seed": raw["seed"],
            "params": raw["n_params"],
            "trainable": raw["n_trainable_params"],
            "config": raw["config"],
            "validation": raw["val_metrics"],
            "train_excluded": excluded,
            "samples": raw["samples"],
            "boost": raw["boost_sweep"],
            "probes": raw["linear_probes"],
            "scalar_probes": raw["linear_probes_scalar_only"],
            "seconds": raw.get("elapsed_sec"),
            "weights": history["release"] if run_id == frozen["source_checkpoint"] else None,
        }
    pairs = {names[k]: v for k, v in scores["pairs"].items()}
    if set(pairs) != {"B1", "B2", "M2v2"}:
        raise ValueError("The audit requires every declared comparator")
    for key, pair in pairs.items():
        for panel in ("full", "filtered"):
            for metric in METRICS:
                diff = runs["M2v3"][panel][metric] - runs[key][panel][metric]
                ci = pair[panel][metric]
                if (
                    not math.isclose(diff, ci["estimate"], abs_tol=1e-10)
                    or not ci["ci95_low"] <= ci["ci95_high"]
                ):
                    raise ValueError(f"Check contrast direction and endpoints for {key} {metric}")
    controls = verified_controls()
    controls["ranks"] = verified_ranks(controls["records"])
    study = {
        "runs": runs,
        "replay": verified_replays(runs),
        "inputs": verified_inputs(splits, scores["runs"]),
        "precision": verified_precision(),
        "probe_check": checked_probes(),
        "paired_readouts": verified_readouts(),
        "ablations": verified_ablations(),
        "qg": verified_qg(),
        "early": verified_early(),
        "controls": controls,
        "pairs": pairs,
        "splits": splits,
        "seed": scores["seed"],
        "logs": {names.get(k, k): v for k, v in logs.items() if k in names}
        | {k: logs[v] for k, v in PAUSED.items()},
        "references": [dict(zip(refs["columns"], row, strict=True)) for row in refs["rows"]],
        "screen": read("_screening"),
        "direct": verified_direct(),
        "overlap_loss": verified_overlap(),
        "source_overlap": verified_source(),
        "resources": verified_resources(),
    }
    study["attribution"] = {"roles": ROLES, "papers": CREDIT, "directions": comparisons(study)}
    study["exposure"] = verified_exposure(study, read("_top_epochs"))
    study["verification"] = verify(study)
    return study
