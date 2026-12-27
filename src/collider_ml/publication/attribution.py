"""Separate method provenance, local fits, controls and quoted benchmark results."""

import math
import re

from .data import METRICS
from .tables import table

# These labels describe the origin of the method. All local weights are our fits.
# Method sources and differences from upstream are linked in README.md and docs/architecture.md.
ROLES = {
    "M2v3": "ours", "M4a": "ours", "M2v2": "ours, earlier", "M1": "our prototype",
    "B1": "prior", "B2": "prior, widened here", "B5a": "prior, paused", "C2": "prior, adapted here",
    "C1a": "our label control", "C1b": "our input control",
}
# Use the credit for the architecture. A table source can be a later comparison paper.
# Exact references and table numbers are in results/_literature.json.
CREDIT = {
    "PFN-r.r.": "Komiske et al.",
    "ParticleNet": "Qu & Gouskos",
    "ParT (longer)": "Qu et al., longer run reported by Petitjean et al.",
    "ParT exp": "Qu et al.",
    "MIParT": "Wu et al.",
    "IAFormer*": "Esmail et al.",
    "LLoCa-Transformer*": "Favaro et al.",
    "L-GATr*": "Brehmer et al.",
    "L-GATr-slim*": "Petitjean et al.",
    "L-GATr-slim*-f.t.": "Petitjean et al., fine-tuning reported by Favaro et al.",
    "PET v2-s": "Bhimji et al.",
    "OmniLearned-s": "Bhimji et al.",
    "OmniLearned-m": "Bhimji et al.",
    "OmniLearned-l": "Bhimji et al.",
}
FIELDS = {**METRICS, "brier": "Brier", "ece_raw": "ECE", "ece_temp_scaled": "ECE(T)", "seconds": "Time"}
HIGHER = {"accuracy", "roc_auc", "r50", "r30"}
SLIM = "L-GATr-slim (prior)"


def label(key):
    """Use one short, visible label in prose, links, headers and row names."""
    return f"{key} ({ROLES[key]})"


# Only apply to generated README fragments. Preserve link destinations and literal code.
_TOKEN = re.compile(r"\]\([^)]+\)|`[^`]+`|\b(" + "|".join(ROLES) + r")\b")


def tagged(markdown):
    """Keep provenance near each mention when sharing paragraphs with the paper's reports."""
    def expand(m):
        key = m.group(1)
        if key is None or markdown.startswith(label(key), m.start()):
            return m[0]
        return label(key)

    return _TOKEN.sub(expand, markdown)


def compare(left, right):
    """Group observed directions without using apparent precision to declare significance."""
    if not left or left.keys() != right.keys() or not left.keys() <= FIELDS.keys():
        raise ValueError("Compare the same measured performance fields on both sides")
    better, worse, equal = [], [], []
    for key, name in FIELDS.items():
        if key in left:
            delta = left[key]-right[key]
            if not math.isfinite(delta):
                raise ValueError(f"Nonfinite comparison for {key}")
            if delta == 0:
                equal.append(name)
            elif (delta > 0) == (key in HIGHER):
                better.append(name)
            else:
                worse.append(name)
    return better, worse, equal


def published_comparison(d, ref):
    """Compare transcribed central values only. Report no between-study inference."""
    task = ref["dataset"]
    ours = {"top": "M2v3", "qg_exp": "M4a"}[task]
    run = d["runs"][ours]
    if run["dataset"] != task:
        raise ValueError("Different tasks")
    fields = ("accuracy", "roc_auc", "r50", "r30")
    directions = compare(*({k: row[k] for k in fields} for row in (run["full"], ref)))
    wording = []
    for direction, keys in zip(("higher", "lower", "equal"), directions, strict=True):
        if keys:
            names = "all four" if len(keys) == len(fields) else ", ".join(keys)
            wording.append(f"{direction} on {names}")
    return label(ours) + " " + " / ".join(wording)


def comparisons(d):
    """Compare only classifiers tested on the same panel and use elapsed training time separately."""
    rows = []

    def add(ours, other, left, right, seconds=None):
        keys = [k for k in FIELDS if k != "seconds"]
        a, b = [{k: m[k] for k in keys} for m in (left, right)]
        if seconds:
            a["seconds"], b["seconds"] = seconds
        groups = [", ".join(items) or "—" for items in compare(a, b)]
        rows.append([ours, other, *groups])

    for key in ("M2v3", "M2v2"):
        for ref in ("B2", "B1", "C2", "M2v2"):
            if key == ref:
                continue
            left, right = d["runs"][key], d["runs"][ref]
            if (left["dataset"], left["full_n"]) != (right["dataset"], right["full_n"]):
                raise ValueError("Unlike test panels")
            add(label(key), label(ref), left["full"], right["full"], (left["seconds"], right["seconds"]))
    q = d["qg"]
    if "comparison" in q:
        c = q["comparison"]
        add(label("M4a")+" · Pythia", SLIM, c["m4a"], c["slim"],
            (d["runs"]["M4a"]["seconds"], q["fit"]["elapsed_sec"]))
        if q["transfer"] and "paired" in q["transfer"]["herwig"]:
            h = q["transfer"]["herwig"]
            add(label("M4a")+" · Herwig", SLIM, h["m4a"]["values"], h["slim"]["values"])
    return rows


def comparison_table(d):
    """Keep the compact overview and interactive explorer synchronized."""
    return table(["Our model", "Compared with", "Better for ours", "Worse for ours", "Equal"], comparisons(d))



def qg_loss_overview(t):
    """Distinguish a same-test loss gap from evaluating one model on another simulation."""
    from .tables import interval

    rows = []
    for key in ("pythia", "herwig"):
        cohort = t[key]
        a, b = [cohort[m]["values"]["nll"] for m in ("m4a", "slim")]
        gap = cohort["paired"]["intervals"]["nll"]
        if not math.isclose(a-b, gap["estimate"], abs_tol=1e-12):
            raise ValueError("Loss contrast does not match the model order")
        winner = "M4a" if a < b else SLIM if b < a else "Equal"
        left, right = f"{a:.6f}", f"{b:.6f}"
        rows.append([
            key.capitalize(), f"**{left}**" if a < b else left, f"**{right}**" if b < a else right,
            interval(gap, "nll", signed=True), winner,
        ])
    changes = {key: interval(row["intervals"]["nll"], "nll", signed=True)
               for key, row in t["changes"].items()}
    p, h = t["pythia"], t["herwig"]
    narrow = p["paired"]["intervals"]["nll"]
    direction = "contradicts" if narrow["estimate"] >= 0 else "agrees with"
    transport = "contradicts" if t["changes"]["m4a"]["intervals"]["nll"]["estimate"] <= 0 else "agrees with"
    return "\n\n".join([
        "**Which model made smaller probability errors?** Lower raw log loss is better. "
        f"We compared the same two fitted models on {p['n']:,} Pythia jets and {h['n']:,} "
        "Herwig jets. Bold marks the lower observed loss in nats per jet.",
        table(["Test jets", "M4a", SLIM, "Left − right [95% interval]", "Lower loss"], rows),
        f"The Pythia result {direction} our prediction that M4a would beat the same-width baseline. "
        f"Moving from Pythia to Herwig changed loss by **{changes['m4a']}** for M4a versus "
        f"**{changes['slim']}** for {SLIM}. The change for M4a {transport} our prediction of higher loss. "
        f"The gap between models changed by {changes['paired']} nats per jet.",
        "The pointwise 95% intervals hold both fits fixed and assume independent samples across simulations. "
        "They exclude training variation and uncertainty "
        "about how well either simulation describes real jets. "
        "[QG predictions and results](reports/reviews/qg-comparison.md) · "
        "[Paired estimates](results/qg_followup/generator_slim.json)",
    ])


def qg_headline(q, study=None):
    """Preserve signed loss contrasts and avoid counting the paused attempt as a comparator."""
    from .qg_reports import linked

    text = linked(q, "reports/reviews/")
    # Only the QG narrative uses this shorthand for the upstream architecture.
    text = text.replace("The original slim QG run B5a remains paused. A fresh same-width fit has started.",
                        "We left B5a unchanged and started a fresh same-width slim fit on QG.")
    if "fit" in q and "comparison" not in q and study:
        m = max(x["val_roc_auc"] for x in study["logs"]["M4a"]["validation"])
        text = text.replace("Frozen test assessment", f"The best logged M4a validation AUC was {m:.6f}. Frozen test assessment")
    if q["transfer"] and "pythia" in q["transfer"]:
        a = q["transfer"]
        if "paired" in a["herwig"]:
            return tagged(qg_loss_overview(a))
        p = a["pythia"]["m4a"]["values"]["nll"]
        h = a["herwig"]["m4a"]["values"]["nll"]
        text = text.replace("Applying the same M4a weights", f"M4a raw loss was {p:.6f} on Pythia "
                            f"and {h:.6f} on Herwig. Applying the same M4a weights")
    return tagged(re.sub(r"\bslim\b", SLIM, text))


def transfer_table(t):
    """Compare the same weights across two generator samples at fixed cuts."""
    from .tables import interval

    metrics, cuts = [], []
    for model, rates in t["cuts"].items():
        name = "M4a" if model == "m4a" else SLIM
        x, y = [t[k][model]["values"] for k in ("pythia", "herwig")]
        for field in ("nll", "roc_auc"):
            metrics.append([name, METRICS[field], f"{x[field]:.6f}", f"{y[field]:.6f}",
                            interval(t["changes"][model]["intervals"][field], field, signed=True)])
        for rate, record in rates.items():
            cuts.append([
                name, rate + "%", f"{record['threshold']:.6g}",
                *(f"{record[domain][kind]['estimate']:.3%}"
                  for kind in ("quark", "gluon") for domain in ("pythia", "herwig")),
            ])
    return "\n\n".join([
        '<a id="same-models-on-independently-simulated-jets"></a>\n\n#### Same models on Pythia and Herwig jets',
        "The change subtracts Pythia from Herwig. Lower NLL and higher AUC are better. "
        "Within a simulation, the models use the same jets. The calculation assumes independence across simulations. "
        "Event identifiers are unavailable to verify independence.",
        table(["Fit", "Measure", "Pythia", "Herwig", "Change and 95% interval"], metrics),
        "Each cut is a fixed quark minus gluon logit threshold chosen on Pythia validation jets. "
        "At a similar quark pass rate, fewer passing gluons are better. The actual quark pass rates "
        "can change, so the two columns must be read together. "
        "[Pass counts and Wilson intervals](reports/reviews/qg-comparison.md)",
        table(["Fit", "Target", "Cut", "Quarks · Pythia", "Quarks · Herwig",
               "Gluons · Pythia", "Gluons · Herwig"], cuts),
    ])


def class_losses(rows):
    """Keep the per-class comparison descriptive. A smaller conditional raw loss is preferable."""
    data = []
    for kind, a, b in rows:
        winner = "M4a" if a < b else SLIM if b < a else "Equal"
        data.append([kind.capitalize(), f"{a:.6f}", f"{b:.6f}", f"{a-b:+.6f}", winner])
    return table(["Class", "M4a", SLIM, "Left − right", "Lower loss"], data)


def qg_details(q, study=None):
    """Keep simulated validation, Pythia test and any generator transfer scores distinct."""
    from .head_to_head import qg_comparison
    from .qg_reports import example_table

    info = [
        "We compare M4a with a new fit of Petitjean et al.’s " + SLIM + " on Pythia. "
        "Both use the same particle identity inputs. Herwig tests the frozen weights, "
        "temperatures and validation thresholds on a different simulation. "
        "[QG comparison, inputs and assumptions](reports/reviews/qg-comparison.md)"
    ]
    if "fit" in q:
        f = q["fit"]
        if study:
            history = study["logs"]["M4a"]
            ours = study["runs"]["M4a"]
            info.extend([
                "The validation rule selected the largest AUC at a scheduled checkpoint. "
                "Hours cover the recorded fits. Separate attempts add cost. "
                "[Original logs](results/_provenance.json) · [Fit record](results/qg_followup/fit.json) "
                "· [Interrupted prefix](reports/reviews/qg-precheckpoint.md)",
                table(["Pythia fit", "Parameters", "Validation jets", "Chosen update", "Validation AUC ↑", "Hours ↓"], [
                    ["M4a", f"{ours['params']:,}", f"{ours['prefix']:,}", f"{history['best_step']:,}",
                     f"{max(x['val_roc_auc'] for x in history['validation']):.6f}", f"{ours['seconds']/3600:.3f}"],
                    [SLIM, f"{f['params']:,}", f"{f['prefix']:,}", f"{f['best_step']:,}",
                     f"{max(f['validation_aucs']):.6f}", f"{f['elapsed_sec']/3600:.3f}"],
                ]),
            ])
    if "comparison" in q:
        info.extend([
            "#### Pythia test",
            "Bold marks the better point estimate. Each interval compares the same QG jets. "
            "The [extra Brier and ECE ranges](reports/reviews/paired-diagnostics-plan.md) use the "
            "same draws. ECE spread is descriptive because binning can bias calibration estimates.",
            qg_comparison(q),
            "Mean raw loss by true class, in nats per jet. The two classes have equal weight in "
            "the overall result. These are descriptive breakdowns. "
            "[Paired predictions and scores](results/qg_followup/comparison.json)",
            class_losses((k, row["m4a"]["nll"], row["slim"]["nll"]) for k, row in q["comparison"]["classes"].items()),
        ])
        if q["transfer"] and "paired" in q["transfer"]["herwig"]:
            h = q["transfer"]["herwig"]
            info.extend([
                "#### Herwig test with frozen Pythia weights", qg_comparison(q, True),
                "Mean raw loss by true class, in nats per jet. "
                "[Frozen predictions and scores](results/qg_followup/generator_slim.json)",
                class_losses((k, h["m4a"]["class_loss"][k], h["slim"]["class_loss"][k]) for k in ("gluon", "quark")),
            ])
        if q["transfer"] and "cuts" in q["transfer"]:
            info.append(transfer_table(q["transfer"]))
        for panel, source in (("Pythia", q["comparison"]), ("Herwig", q["transfer"])):
            if source and source.get("examples") and "slim" in source["examples"][0]["quark"]:
                info.extend([
                    f"**{panel} examples.** Raw quark probabilities for the same simulated jets. "
                    "Larger favors a true quark, smaller a true gluon.",
                    example_table(source["examples"]).replace("Slim P(quark)", SLIM+" P(quark)"),
                ])
    return tagged("\n\n".join(info))
