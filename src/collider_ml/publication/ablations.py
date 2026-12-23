"""Report validation-only component interventions without interpreting them as training arms."""


from collider_ml.evaluation.ablation import CONDITIONS, DIRECTIONS, MODELS, UNMODIFIED
from collider_ml.evaluation.ablation_records import DIRECTORY, verify

from .data import ROOT, update
from .tables import table

NAMES = {
    UNMODIFIED: "Intact", "pair": "Pair", "sv": "S→V", "vs": "V→S",
    "last_pair": "Final pair gate only", "last_sv": "Final S→V identity",
}


def label(key):
    """Use the notation of the analysis plan throughout tables, figure and UI."""
    if key.startswith("half_"):
        return "Half " + NAMES[key[5:]]
    return " + ".join(NAMES[k] for k in key.split("+"))


def verified_ablations():
    """Connect all reported estimates to all ordered validation logits."""
    checked = {}
    for model in MODELS:
        if (DIRECTORY / (model+".json")).exists():
            checked[model] = verify(model, include_decisions=True)
    return {"records": checked, "labels": {k: label(k) for k in CONDITIONS}}


def number(x):
    """Do not round a small nonzero estimate or limit to zero."""
    return format(x, "+.6f") if abs(x) >= 1e-4 else format(x, "+.4g")


def ci(row):
    """Show the sign for raw loss relative to the intact model."""
    return f"{number(row['estimate'])} [{', '.join(map(number, row['ci95']))}]"


def totals(item):
    """Count time for forward passes separately from scoring and publication."""
    return sum(s["seconds"] for s in item["steps"].values())


def schedule(d):
    """Separate measured pass times from a rough projection for unmeasured models."""
    records = d["ablations"]["records"]
    count = len(CONDITIONS)
    remaining = [k for k in MODELS if k not in records]
    elapsed = sum(map(totals, records.values()))
    text = (
        f"The [interventions](reviews/ablation-plan.md) use {count} validation passes per classifier, "
        "including the intact result, two last-block checks, all combinations of removals and "
        f"three half-strength changes. [Checked](reviews/ablations.md) {count * len(records)} "
        f"of {count * len(MODELS)} passes. Recorded pass time {elapsed/60:.1f} min on local hardware. "
        "No retraining or cloud billing."
    )
    if remaining:
        seconds = sum(d["replay"][k]["elapsed_sec"] for k in remaining) * count / 2
        text += (
            f" Remaining classifiers include {', '.join(remaining)}. Budget roughly {seconds/3600:.1f} h "
            "for those complete sets, using half the earlier [validation plus test replay time]"
            "(../results/replay/) per pass. That proxy includes loading and diagnostics. Actual time "
            "can differ. The counter advances only after checking a complete classifier."
        )
    return text


def finding(key, item):
    """Always give all three single removals, even when an effect is weak or reversed."""
    group = item["scores"]
    rows = group["states"]
    contrast = ", ".join(f"{label(k)} {number(rows[k]['difference']['estimate'])}" for k in DIRECTIONS)
    joint = "pair+sv+vs"
    cut = item["decisions"][joint]
    return (
        f"{key} used {group['n']:,} retained validation jets. Turning off each addition separately "
        f"changed raw log loss by {contrast} nats per jet. Positive changes mean worse predictions. "
        f"Removing all three changed {rows[joint]['changed_decisions']:,} class decisions. "
        f"At the same zero logit-difference cut the edited network predicted class one on "
        f"{cut['positive']:,} of {group['n']:,} jets, with AUC {rows[joint]['roc_auc']:.6f}."
    )


def summary(checked):
    """Report the preselected main model separately from coverage of the full protocol."""
    records = checked["records"]
    status = f"Validation-only interventions cover {len(records)} of {len(MODELS)} eligible classifiers."
    if "M2v3" in records:
        status += " " + finding("M2v3", records["M2v3"])
    return status + (
        " Pair is the additive attention bias. S→V and V→S are the extra scalar-to-vector "
        "and vector-to-scalar projections. These changes test reliance by fitted networks. "
        "Training with the component absent could give different results."
    )


def measurements(checked):
    """Present controls, interaction contrasts, sample support and measured resource costs."""
    rows = [summary(checked)]
    if not checked["records"]:
        return rows[0]
    rows.extend([
        "![Effect of removing or halving each added term on raw validation loss](../../assets/figures/ablation.png)",
        "**Additional descriptive check after seeing M2v3.** We decomposed every condition's existing "
        "decisions at the original threshold into true negatives (TN), false positives (FP), false negatives "
        "(FN) and true positives (TP). Exact ties count as positive. We independently check the rank sum "
        "against AUC and the confusion matrix against accuracy. The three score summaries are logit differences "
        "for class one minus class zero. AUC depends on order. If even the largest difference is below zero, "
        "every prediction is negative at this cut, regardless of how well the scores rank jets. No threshold "
        "was refitted. [Decision thresholds](https://scikit-learn.org/stable/modules/classification_threshold.html) "
        "· [Calculation](../../src/collider_ml/evaluation/ablation_cuts.py)",
        "Brackets give approximate pointwise 95% intervals. For the last pair control and last S→V "
        "identity, both logits must match before exclusions as well. Half means half strength "
        "with the other paths present. All other edited terms are removed. A positive interaction "
        "means a positive finite difference of losses as defined in the [protocol](ablation-plan.md).",
    ])
    for key, record in checked["records"].items():
        s, source = record["scores"], record["source"]
        states = s["states"]
        count = s["n"]
        task = "Top" if source["task"] == "top" else "QG"
        hardware = [x["hardware"] for x in record["steps"].values()]
        rows.extend([
            f"### {key} · {task}",
            f"[All validation logits](../../results/ablations/{key}.npz) · [Measured statistics](../../results/ablations/{key}.json) "
            f"· [Pinned weights](https://huggingface.co/{source['release']['repo']}/tree/{source['release']['revision']})",
            f"Retained {count:,} of {source['n_raw']:,} validation jets, with {s['class_counts'][0]:,} class zero "
            f"and {s['class_counts'][1]:,} class one. The intact classifier and both last-block checks "
            "matched both logits on every original row. All statistics below use only the retained rows.",
            table(
                ["Edit", "NLL", "Δ NLL [95% CI]", "AUC", "Accuracy", "Corrected", "Introduced"],
                ([label(k), f"{x['nll']:.7f}", ci(x["difference"]), f"{x['roc_auc']:.6f}",
                  f"{x['accuracy']:.4%}", f"{x['improved']:,}", f"{x['harmed']:,}"] for k, x in states.items()),
            ),
            "Corrected and introduced count mistakes. Exact counts rows where both logits match. "
            "The probability columns compare the class-one probability to the intact model. "
            "The last column counts changes above the fixed absolute probability threshold.",
            table(
                ["Edit", "Exact", "Class flips", "Mean abs. Δp", "Max abs. Δp", "Above 10⁻⁴"],
                ([label(k), f"{x['same_rows']:,}", f"{x['changed_decisions']:,}",
                  f"{x['mean_probability_error']:.6g}", f"{x['max_probability_error']:.6g}",
                  f"{x['above_threshold']:,}"] for k, x in states.items()),
            ),
            table(
                ["Edit", "TN", "FP", "FN", "TP", "Ties", "Min", "Median", "Max"],
                ([label(k), *(f"{x[cat]:,}" for cat in ("tn", "fp", "fn", "tp", "ties")),
                  *(f"{x[stat]:+.5g}" for stat in ("min", "median", "max"))]
                 for k, x in record["decisions"].items()),
            ),
            table(["Joint removal", "Interaction [95% CI]", "Standard error"],
                  ([label(k), ci(x), f"{x['se']:.6g}"] for k, x in s["interactions"].items())),
            "For illustration, the first retained validation row of each class. Entries give the "
            "uncalibrated probability of class one for the intact model and the named removals.",
            table(["Row", "Truth", "Intact", "Pair", "S→V", "V→S", "All three"],
                  ([row["row"], truth, *(f"{row['probabilities'][k]:.6g}"
                    for k in (UNMODIFIED, *DIRECTIONS, "pair+sv+vs"))]
                   for truth, row in s["examples"].items())),
            f"Forward passes took {totals(record)/60:.2f} minutes in total on {record['device']}. "
            f"Peak PyTorch allocation {max(h['vram_peak_gb'] for h in hardware):.2f} GiB. "
            f"Maximum sampled reservation {max(h['vram_reserved_gb'] for h in hardware):.2f} GiB, "
            f"maximum sampled system memory use {max(h['ram_used_gb'] for h in hardware):.2f} GiB. "
            f"System CPU samples ranged from {min(h['cpu_percent'] for h in hardware):.1f}% "
            f"to {max(h['cpu_percent'] for h in hardware):.1f}%. Local compute, no cloud billing. "
            "Durations include batching and transfers and exclude source checks, scoring and publication.",
        ])
    return "\n\n".join(rows)


def render(checked):
    update(ROOT/"reports/reviews/ablations.md", {"measurements": measurements(checked)})
