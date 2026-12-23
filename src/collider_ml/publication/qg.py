"""Checked QG releases. Keep the original eight evaluations and subsequent work distinct."""

import numpy as np
from scipy.special import expit

from collider_ml.evaluation.control_records import check_numbers, load_arrays
from collider_ml.evaluation.evidence import binary_scores
from collider_ml.evaluation.generator import MODELS, population
from collider_ml.evaluation.generator_inputs import verified_inputs
from collider_ml.evaluation.generator_records import analyze, reference_replay
from collider_ml.evaluation.prefix import check_recovery
from collider_ml.evaluation.qg_assessment import assess
from collider_ml.evaluation.qg_followup import DIRECTORY, PREFIX, STEPS
from collider_ml.evaluation.qg_records import verify_fit

from .data import RESULTS, read
from .usage import sampled_usage

LABELS = {"m4a": "M4a", "slim": "Slim", "paired": "M4a − slim"}
DOMAINS = {"pythia": "Pythia", "herwig": "Herwig", "changes": "Herwig − Pythia"}


def phases(files):
    """Stop publication if any stage is incomplete, out of order or silently skipped."""
    expected = {
        "fit": {"fit.json", "trajectory.npz"},
        "comparison": {"predictions.npz", "draws.npz", "assessment.json", "comparison.json", "diagnostics.npz"},
        **{f"generator_{name}": {
            f"herwig_{name}_started.json", f"herwig_{name}.json", f"herwig_{name}.npz",
            f"generator_{name}.json", f"generator_{name}_draws.npz",
        } for name in MODELS},
    }
    complete = []
    for i, (name, group) in enumerate(expected.items()):
        if files & group:
            if len(complete) != i or group - files:
                raise ValueError(f"Incomplete or out-of-order stage {name}")
            complete.append(name)
    return tuple(complete)


def populations():
    """Uncapped kinematic and multiplicity checks, with the cap applied only to the baseline."""
    meta, h = verified_inputs()
    p = load_arrays(RESULTS / "frozen/qg_exp.npz", read("_split_audit")["qg_exp"]["panel_sha256"])
    samples = {
        "pythia": ("test", p["test_y"], p["test_length"], p["test_keep"]),
        "herwig": ("herwig", h["labels"], h["length"], h["keep"]),
    }
    data = {"overlap": meta["overlap"]}
    for name, (key, y, lengths, keep) in samples.items():
        pt, rap = h[key+"_pt"], h[key+"_abs_y"]
        if (
            pt.shape != y.shape or rap.shape != y.shape or not np.isfinite(pt+rap).all()
            or np.any(rap < 0) or not np.array_equal(np.flatnonzero(lengths > 128), h[key+"_over"])
        ):
            raise ValueError("Invalid generator kinematics")
        data[name] = {
            **population(y[keep], lengths[keep]), "above_cap": int((lengths > 128).sum()),
            "raw": len(y), "min_pt": float(pt.min()), "max_pt": float(pt.max()),
            "max_y": float(rap.max()), "outside_y": int((rap >= 1.7).sum()),
            "outside_pt": int(((pt < 500) | (pt > 550)).sum()),
        }
    return data


def decision(row, transport=False):
    """Keep the directional prediction separate from pointwise interval precision."""
    x, lo, hi = (row[k] for k in ("estimate", "ci95_low", "ci95_high"))
    if not np.isfinite([lo, x, hi]).all() or lo > hi:
        raise ValueError("Missing or invalid interval")
    labels = ("Herwig", "Pythia") if transport else ("M4a", "slim")
    return {
        "lower": labels[0] if x < 0 else labels[1] if x > 0 else "tie",
        "unresolved": lo <= 0 <= hi,
        "contradicts": x <= 0 if transport else x >= 0,
    }


def fit_summary(fit):
    """Keep measured hardware peaks distinct from sampled host telemetry."""
    rows = fit["history"]
    train = fit["config"]["training"]
    val = [r for r in rows if "val_roc_auc" in r]
    keys = ("best_step", "selected_state", "elapsed_sec", "epochs", "gpu", "params", "trainable",
            "total_steps", "weights_sha256", "restarts", "code", "samples", "validation_aucs")
    return {
        **{k: fit[k] for k in keys},
        "validation": val, "prefix": PREFIX, "seed": fit["config"]["seed"],
        "device": sampled_usage(rows),
        "visits": STEPS[-1] * train["batch_size"] * train["grad_accum_steps"],
        "train": [[r["step"], r["loss_total"]] for r in rows if "loss_total" in r],
        "peaks": {k: max(r[k] for r in rows) for k in (
            "cpu_percent", "ram_used_gb", "vram_peak_gb", "vram_reserved_gb",
        )},
    }


def recovery(fit):
    """Recheck the prefix, first sampler state and any completed trajectory together."""
    old = read("qg_followup/precheckpoint")
    replayed = read("qg_followup/replayed_prefix")
    epoch = DIRECTORY/"epoch-1.npz"
    record = check_recovery(old, replayed, first_state=epoch.read_bytes())
    if fit is not None:
        if record != check_recovery(old, fit):
            raise ValueError("Completed fit differs from the recovered prefix")
        # Compare actual RNG bytes, independently of the NPZ compression format.
        with np.load(epoch, allow_pickle=False) as first, np.load(DIRECTORY/"trajectory.npz", allow_pickle=False) as trace:
            np.testing.assert_array_equal(trace["epoch_states"][0], first["state"])
    return record


def class_summary(contrasts, original, new):
    """Derive both class means from the frozen logits and verify the saved paired differences."""
    labels = new["test_targets"]
    result = {}
    for i, label in enumerate(("gluon", "quark")):
        rows = labels == i
        row = dict(contrasts[label])
        if int(rows.sum()) != row["n"]:
            raise ValueError(f"Different {label} denominators")
        for key, source in zip(MODELS, (original, new), strict=True):
            scores = binary_scores(source["test_logits"][rows])
            row[key] = {
                "nll": float(np.logaddexp(0., (1 - 2*i)*scores).mean()),
                "accuracy": float(((scores >= 0) == i).mean()),
            }
        for metric, delta in (("nll", "loss_delta"), ("accuracy", "accuracy_delta")):
            np.testing.assert_allclose(row["m4a"][metric] - row["slim"][metric], row[delta], atol=1e-12, rtol=0)
        result[label] = row
    return result


def verified():
    """Build the public evidence in sequence. Unobserved phases have no scores."""
    stages = phases({p.name for p in DIRECTORY.iterdir()})
    fit = verify_fit() if stages else None
    data = {"stages": list(stages), "sources": populations(), "transfer": None, "receipts": {},
            "recovery": recovery(fit)}
    if not stages:
        return data
    data["fit"] = fit_summary(fit)
    if "comparison" not in stages:
        return data
    scores, result = assess(fit=fit)
    _, original = reference_replay()
    new = load_arrays(DIRECTORY/"predictions.npz", result["provenance"]["predictions_sha256"])
    rows = [e["index"] for e in result["samples"]]
    probabilities = {
        k: expit(binary_scores(m["test_logits"][rows])) for k, m in zip(MODELS, (original, new), strict=True)
    }
    data["comparison"] = {
        **scores, "decision": decision(scores["paired"]["nll"]),
        "classes": class_summary(scores["classes"], original, new),
        "slim_intervals": {
            k: {**v, "estimate": scores["slim"][k]} for k, v in result["bootstrap"]["model_a"].items()
        },
        "slim_mass": result["mass_sculpting"], "slim_probes": result["linear_probes"],
        "slim_boost": result["boost_sweep"],
        "seconds": result["assessment_seconds"], "peak_gib": result["assessment_peak_gib"],
        "examples": [
            {
                "row": r["index"], "label": r["true_label"], "n": r["multiplicity"],
                "mass": r["jet_mass"], "quark": {k: float(z[i]) for k, z in probabilities.items()},
            }
            for i, r in enumerate(result["samples"])
        ],
    }
    if (DIRECTORY / "layout.json").exists() or (DIRECTORY / "layout.npz").exists():
        from collider_ml.evaluation.layout_records import verified as layouts

        data["layout"] = layouts()
    for key in MODELS:
        if f"generator_{key}" not in stages:
            break
        receipt = read(f"qg_followup/herwig_{key}")
        start = read(f"qg_followup/herwig_{key}_started")
        if any(value != receipt[k] for k, value in start.items()):
            raise ValueError("External inference log changed")
        data["receipts"][key] = {
            "seconds": receipt["seconds"], "end": receipt["end"], "release": receipt["release"],
            "replayed": sum(x["same_rows"] for x in receipt["pythia"].values()),
            "replay_seconds": receipt["replay_seconds"],
        }
        transfer = analyze(key, fit, scores, result)
        for domain in ("pythia", "herwig"):
            measured = data["sources"][domain]
            check_numbers({k: measured[k] for k in ("n", "multiplicity", "count_auc")}, transfer[domain])
        data["transfer"] = {
            **transfer, "decision": decision(transfer["changes"]["m4a"]["intervals"]["nll"], transport=True)
        }
    return data
