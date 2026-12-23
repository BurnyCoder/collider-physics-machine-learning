"""Pair each diagnostic with a reference appropriate to its question and sample."""

import math

from .attribution import SLIM
from .tables import table

TOP = ("M2v3", "B2", "B1", "M2v2", "C2")


def controls(d):
    """The original AUC band and constant probability have distinct purposes."""
    rows = []
    lo, hi = d["controls"]["band"]
    for k in ("C1a", "C1b"):
        p = d["runs"][k]["full"]
        inside = lo <= p["roc_auc"] <= hi
        rows.append([
            k, f"{p['roc_auc']:.6f}", f"{p['roc_auc']-.5:+.6f}", "Pass" if inside else "Fail",
            f"{p['nll']:.6f}", f"{p['nll']-math.log(2):+.6f}",
        ])
    rows.insert(0, ["Constant ½", f"{.5:.6f}", "0", "Reference", f"{math.log(2):.6f}", "0"])
    ref = d["runs"]["M2v2"]["full"]
    rows.append(["M2v2 · intact inputs", f"{ref['roc_auc']:.6f}", f"{ref['roc_auc']-.5:+.6f}",
                 "Reference for C1b", f"{ref['nll']:.6f}", f"{ref['nll']-math.log(2):+.6f}"])
    return table(
        ["Full Top test", "AUC", "Δ vs ½", f"Control band {lo}–{hi}", "NLL ↓", "Δ vs constant"], rows,
    )


def followup(c):
    """All control states use the same B jets, including the state chosen on A."""
    first, last = map(str, (c["steps"][0], c["steps"][-1]))
    rows = []
    for r in c["records"]:
        i = r["cell"]
        y = r["assessment"]
        chosen = r["selection"]["selected"]
        mean = c["ranks"]["states"][f"cell{i}_{last}"]["joint"]["mean"]
        rows.append([
            f"Our control {i}", f"{y[first]['roc_auc']:.5f}", f"{y[str(chosen)]['roc_auc']:.5f}",
            f"{y[last]['roc_auc']:.5f}", f"{y[last]['roc_auc']-.5:+.5f}", f"{mean:.5f}",
            f"{y[last]['roc_auc']-mean:+.5f}",
        ])
    return table(
        ["Validation B", "Untrained AUC", "A chose", "Fixed final", "Final − ½", "Joint mean", "Final − joint"],
        rows,
    )


def symmetry(d):
    """Report the original error with detected decision flips for all eligible networks."""
    rows = []
    for k in (*TOP, "M4a"):
        r = d["replay"][k]["boosts"]
        if not r:
            continue
        def flips(mode, record=r):
            return f"{record[mode]['any_flips']:,}/{record[mode]['n']:,}"
        def peak(mode, record=r):
            return max(x["abs_prob_err_max"] for x in record[mode]["gammas"].values())
        gamma = d["runs"][k]["boost"]["joint_spurions"]["gamma_5.0"]
        rows.append([
            k, f"{gamma['rel_logit_err_mean']:.5g}", flips("joint_spurions"), flips("fixed_lab_spurions"),
            flips("joint_double"), f"{peak('joint_spurions'):.5g}", f"{peak('joint_double'):.5g}",
        ])
    if "comparison" in d["qg"]:
        c = d["qg"]["comparison"]
        joint, lab = (c["diagnostics"]["boost"][k] for k in ("joint_spurions", "fixed_lab_spurions"))
        fp64 = c["diagnostics"]["boost"]["joint_double"]
        gamma = c["slim_boost"]["joint_spurions"]["gamma_5.0"]
        rows.append([SLIM + " · QG", f"{gamma['rel_logit_err_mean']:.5g}",
                     f"{joint['any_flips']:,}/{joint['n']:,}", f"{lab['any_flips']:,}/{lab['n']:,}",
                     f"{fp64['any_flips']:,}/{fp64['n']:,}", f"{joint['max_change']:.5g}",
                     f"{fp64['max_change']:.5g}"])
    return table(
        ["Classifier", "Joint error · γ=5 ↓", "Joint FP32", "Fixed lab FP32", "Joint FP64",
         "Max joint Δp (FP32)", "Max joint Δp (FP64)"], rows,
    )


def rankings(d):
    """Use only the identical population for a comparison to a one-feature ranking."""
    rows = []
    for ds, keys, ref, name in (
        ("top", TOP, "proximity", "Nearer the reference top mass"),
        ("qg_exp", ("M4a",), "negative_count", "Fewer particles"),
    ):
        full = d["inputs"]["conditional"][ds]["full"]
        baseline = full[ref]["auc"]
        models = {k: full[k]["auc"] for k in keys}
        if ds == "qg_exp" and "comparison" in d["qg"]:
            models[SLIM] = d["qg"]["comparison"]["slim"]["roc_auc"]
        for k, auc in models.items():
            rows.append([k, f"{auc:.6f}", name, f"{baseline:.6f}", f"{auc-baseline:+.6f}"])
    return table(["Filtered test", "AUC ↑", "Ranking without training", "Reference score", "Δ AUC"], rows)


def readouts(d):
    """Compare the historical prefix with its own peers and the retained subset separately."""
    from .probes import score_text

    rows = []
    records = d["probe_check"]["records"]
    items = [(k, d["runs"][k]["probes"], records[k]["scores"]) for k in (*TOP, "M4a")]
    if "comparison" in d["qg"]:
        q = d["qg"]["comparison"]
        items.append((SLIM + " · QG", q["slim_probes"], q["diagnostics"]["readout_comparison"]["slim"]))
    for k, old, scores in items:
        rows.append([
            k, *(score_text(old[x]["r2"]) for x in ("jet_mass", "multiplicity", "tau3")),
            *(score_text(scores[x]["fixed"]["estimate"]) for x in ("jet_mass", "tau32", "kt_tau32")),
            *(score_text(scores["kt_tau32"][m]["estimate"]) for m in ("permuted", "constant")),
        ])
    return table(
        ["Test R² ↑", "Original mass", "Count", "Approx. τ₃", "Retained mass", "Local τ₃/τ₂",
         "FastJet τ₃/τ₂", "Shuffled", "Mean"], rows,
    )


def edits(d):
    """Compare each edit with the identical network without that edit, at fixed weights."""
    rows = []
    for key, r in d["ablations"]["records"].items():
        states = r["scores"]["states"]
        ref = states["intact"]
        def loss(k, record=states):
            item = record[k]
            return f"{item['nll']:.6g} ({item['difference']['estimate']:+.5g})"
        all_off = "pair+sv+vs"
        decisions = r["decisions"]
        rows.append([
            key, f"{ref['nll']:.6g}", *(loss(k) for k in ("pair", "sv", "vs", all_off)),
            f"{ref['roc_auc']:.6f} → {states[all_off]['roc_auc']:.6f}",
            f"{decisions['intact']['positive']:,} → {decisions[all_off]['positive']:,}",
        ])
    return table(["Validation", "Intact NLL ↓", "Pair off (Δ)", "S→V off (Δ)", "V→S off (Δ)",
                  "All off (Δ)", "AUC · intact → all off", "Positive calls · intact → all off"], rows)


def trajectory(d):
    """Compare the same logged quantities. The best validation AUC need not minimize loss."""
    rows = []
    for k in ("M2v3", "B2", "B1", "M2v2", "M4a", "B5a"):
        log = d["logs"][k]
        values = log["validation"]
        best = next(row for row in values if row["step"] == log["best_step"])
        first, last = values[0], values[-1]
        rows.append([k, f"{first['step']:,} → {last['step']:,}",
                     f"{first['val_loss']:.5f} → {last['val_loss']:.5f}",
                     f"{min(x['val_loss'] for x in values):.5f}", f"{best['step']:,}",
                     f"{best['val_roc_auc']:.6f}"])
    if "fit" in d["qg"]:
        f = d["qg"]["fit"]
        values = f["validation"]
        rows.append([SLIM+" · QG", f"{values[0]['step']:,} → {values[-1]['step']:,}",
                     f"{values[0]['val_loss']:.5f} → {values[-1]['val_loss']:.5f}",
                     f"{min(x['val_loss'] for x in values):.5f}", f"{f['best_step']:,}",
                     f"{max(f['validation_aucs']):.6f}"])
    return table(["Fit", "Logged validation steps", "First → last loss ↓", "Lowest logged loss", "Best AUC step", "AUC ↑"], rows)
