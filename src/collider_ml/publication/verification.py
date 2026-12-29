"""Reconstruct the December 29 checks directly from saved scores without loading a model."""

import numpy as np
from scipy.special import expit, logsumexp
from sklearn.metrics import roc_auc_score

from .data import COHORT, RESULTS, read
from .early_comparisons import joint_wins
from .tables import table

REVIEW = "independent-2026-12-29.md"


def classify(y, scores):
    """Use both coordinates in float64. Zero margin predicts signal in this study."""
    x = np.asarray(scores, dtype=float)
    if x.shape != (len(y), 2) or not np.isfinite(x).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError("Require one finite pair per binary label and both classes")
    correct = (x[:, 1] >= x[:, 0]) == y
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.logsumexp.html
    loss = logsumexp(x, axis=1) - x[np.arange(len(y)), y]
    return correct, dict(accuracy=correct.mean(), nll=loss.mean(),
                         roc_auc=roc_auc_score(y, x[:, 1] - x[:, 0]))


def disagreement(left, right):
    """Count both directions. Jets classified correctly or incorrectly by both cancel."""
    return int(np.sum(left & ~right)), int(np.sum(~left & right))


def paired(study):
    """Compare the preselected Top panels on the same ordered jets in each pair."""
    frozen = RESULTS / "frozen"
    with np.load(frozen / "top.npz") as data, np.load(frozen / "top_source_groups.npz") as groups:
        y, keep = data["test_y"], data["test_keep"]
        np.testing.assert_array_equal(keep, groups["full"][-len(y):] == 0)
        masks = {"full": np.ones_like(keep), "filtered": keep,
                 "truth": keep & (groups["truth"][-len(y):] <= 0)}
    out = []
    for panel, mask in masks.items():
        metrics, correct = {}, {}
        for key in ("M2v3", "B1", "B2"):
            r = study["runs"][key]
            with np.load(frozen / (r["id"] + ".npz")) as a:
                np.testing.assert_array_equal(a["test_targets"], y)
                correct[key], metrics[key] = classify(y[mask], a["test_logits"][mask])
            expected = (study["source_overlap"]["panels"]["truth"]["values"][key]
                        if panel == "truth" else r[panel])
            for name, point in metrics[key].items():
                np.testing.assert_allclose(point, expected[name], atol=1e-10, rtol=0)
        for key in ("B1", "B2"):
            left, right = disagreement(correct["M2v3"], correct[key])
            delta = {k: float(v - metrics[key][k]) for k, v in metrics["M2v3"].items()}
            np.testing.assert_allclose((left - right) / mask.sum(), delta["accuracy"], atol=1e-10, rtol=0)
            out.append(dict(panel=panel, baseline=key, n=int(mask.sum()), only_main=left,
                            only_baseline=right, delta=delta))
    return out


def sample_rows():
    """Check all saved decisions and tolerances against the raw validation pairs."""
    sample = read("_validation_sample")
    if (sample["device"], sample["atol"], sample["rtol"]) != ("cpu", 1e-5, 1.3e-6):
        raise ValueError("Changed validation comparison protocol")
    rows = []
    for task in ("top", "qg_exp"):
        panel = sample[task]
        inputs = (read("controls/inputs")["panel"] if task == "top"
                  else read("qg_followup/inputs")["panels"])
        if panel["val_panel_sha256"] != inputs["val"]:
            raise ValueError(f"Wrong validation input identity for {task}")
        ids = np.arange(8) * (panel["validation_size"] - 1) // 7
        np.testing.assert_array_equal(ids, panel["indices"])
        for key, row in panel["models"].items():
            if key == "QG slim":
                fit = read("qg_followup/assessment")
                run, path = fit["run_id"], "qg_followup/predictions.npz"
                release = read("qg_followup/herwig_slim_started")["release"]
                sha = fit["provenance"]["predictions_sha256"]
            else:
                run = COHORT[key][0]
                path = f"frozen/{run}.npz"
                release = read("_provenance")[run]["release"]
                sha = read("frozen/manifest")[run]["sha256"]
            if (row["run_id"], row["release"], row["predictions_sha256"]) != (run, release, sha):
                raise ValueError(f"Mismatched validation release for {key}")
            with np.load(RESULTS / path) as archive:
                labels = archive["val_targets"]
                if len(labels) != panel["validation_size"]:
                    raise ValueError(f"Wrong validation size for {key}")
                np.testing.assert_array_equal(labels[ids], panel["labels"])
                x = archive["val_logits"][ids].astype(float)
            np.testing.assert_array_equal(x, row["archived_logits"])
            z = np.asarray(row["cpu_logits"], dtype=float)
            if z.shape != x.shape or not np.isfinite([x, z]).all():
                raise ValueError("Invalid sampled logits")
            diff = np.abs(z - x)
            outside = (diff > sample["atol"] + sample["rtol"] * np.abs(x)).any(axis=1)
            margins = np.diff([x, z], axis=2).squeeze(2)
            changes = (margins[0] >= 0) != (margins[1] >= 0)
            np.testing.assert_array_equal(outside, row["outside_tolerance"])
            np.testing.assert_array_equal(changes, row["changed_decision"])
            exact = int((diff == 0).all(axis=1).sum())
            maxima = dict(logit=float(diff.max()), margin=float(np.abs(np.diff(margins, axis=0)).max()),
                          probability=float(np.abs(np.diff(expit(margins), axis=0)).max()))
            np.testing.assert_equal(exact, row["exact_rows"])
            for name, value in maxima.items():
                np.testing.assert_allclose(value, row[f"max_abs_{name}"], rtol=0, atol=1e-15)
            rows.append(dict(model=key, n=len(x), exact=exact, flagged=int(outside.sum()),
                             changed=int(changes.sum()), **maxima))
    if sorted(r["model"] for r in rows) != sorted((set(COHORT) - {"C1b"}) | {"QG slim"}):
        raise ValueError("Incomplete checkpoint coverage")
    return rows


def verify(study):
    """Carry one checked summary through the paper, web data and review."""
    rows = sample_rows()
    totals = {k: sum(row[k] for row in rows) for k in ("n", "exact", "flagged", "changed")}
    return dict(models=rows, totals=totals, pairs=paired(study), wins=joint_wins(study["early"]))


def headline(checks):
    """Count model–jet pairs, since several classifiers see the same selected jets."""
    t = checks["totals"]
    return (
        f"On fixed validation examples, {t['flagged']} of {t['n']} model–jet pairs exceeded "
        f"the raw score tolerance on CPU. Predicted classes changed in {t['changed']} pairs. "
        "The same jets recur across models. This small check cannot estimate the mismatch rate."
    )


def tables(checks):
    """Report each comparison regardless of sign and each validation run regardless of drift."""
    pairs = table(
        ["Panel", "Prior", "Jets", "Only M2v3 right", "Only prior right", "Δ accuracy (pp)", "Δ AUC", "Δ loss"],
        [[p["panel"], p["baseline"], f"{p['n']:,}", f"{p['only_main']:,}", f"{p['only_baseline']:,}",
          f"{100*p['delta']['accuracy']:+.3f}", f"{p['delta']['roc_auc']:+.6f}", f"{p['delta']['nll']:+.6f}"]
         for p in checks["pairs"]],
    )
    sample = table(
        ["Model", "Pairs", "Exact", "Outside tolerance", "Class changes", "Max ∣Δ logit∣",
         "Max ∣Δ margin∣", "Max ∣Δ probability∣"],
        [[r["model"], r["n"], r["exact"], r["flagged"], r["changed"],
          *(f"{r[k]:.6g}" for k in ("logit", "margin", "probability"))] for r in checks["models"]],
    )
    return {"paired": pairs, "sample": headline(checks) + "\n\n" + sample}
