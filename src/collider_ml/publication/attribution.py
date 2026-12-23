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


def comparison_table(d):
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
    return table(
        ["Our model", "Compared with", "Better for ours", "Worse for ours", "Equal"], rows,
    )



def qg_headline(q):
    """Preserve signed loss contrasts and avoid counting the paused attempt as a comparator."""
    from .qg_reports import linked

    text = linked(q, "reports/reviews/")
    # Only the QG narrative uses this shorthand for the upstream architecture.
    text = text.replace("The original slim QG run B5a remains paused. A fresh same-width fit has started.",
                        "We left B5a unchanged and started a fresh same-width slim fit on QG.")
    return tagged(re.sub(r"\bslim\b", SLIM, text))


def qg_details(q):
    """Keep simulated validation, Pythia test and any generator transfer scores distinct."""
    from .tables import interval, number

    info = [
        "We compare M4a with a new fit of Petitjean et al.’s " + SLIM + " on Pythia. "
        "Both use the same particle identity inputs. Herwig tests the frozen weights, "
        "temperatures and validation thresholds on a different simulation. "
        "[QG comparison, inputs and assumptions](reports/reviews/qg-comparison.md)"
    ]
    if "fit" in q:
        f = q["fit"]
        info.append(f"Validation selected step {f['best_step']:,} of {f['total_steps']:,} for "
                    f"{SLIM} at AUC {max(f['validation_aucs']):.6f}. "
                    "[Fit record](results/qg_followup/fit.json)")
    if "comparison" in q:
        c = q["comparison"]
        rows = []
        fields = [k for k in FIELDS if k != "seconds"]
        contrasts = []

        def row(domain, method, scores):
            rows.append([domain, method, *(number(scores[k], k) for k in fields)])

        def paired(domain, values):
            contrasts.append([domain, *(interval(values[k], k, signed=True) for k in METRICS)])

        row("Pythia", "M4a", c["m4a"])
        row("Pythia", SLIM, c["slim"])
        paired("Pythia", c["paired"])
        if q["transfer"]:
            h = q["transfer"]["herwig"]
            row("Herwig", "M4a", h["m4a"]["values"])
            if "paired" in h:
                row("Herwig", SLIM, h["slim"]["values"])
                paired("Herwig", h["paired"]["intervals"])
        info.extend([
            table(["Simulation", "Model", *(FIELDS[k] for k in fields)], rows),
            "M4a minus " + SLIM + " with pointwise 95% paired intervals within each simulation. "
            "Lower loss and higher accuracy, AUC and rejection favor M4a. Intervals spanning "
            "zero leave the direction unresolved.",
            table(["Simulation", *METRICS.values()], contrasts),
        ])
    return tagged("\n\n".join(info))
