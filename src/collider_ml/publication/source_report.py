"""Separate identical detector inputs from repeated truth in the publication."""

from collider_ml.evaluation.evidence import SPLITS
from collider_ml.evaluation.source_momenta import KEYS

from .attribution import label
from .data import ROOT, update
from .head_to_head import scored_rows
from .tables import table

NAMES = {"full": "Whole input", "truth": "Signal truth", "three": "Leading three", "lead": "Leading one"}


def finding(d):
    """Report the source of the new matches, without treating momentum as an event ID."""
    old, new = (sum(d["panels"][k]["class_counts"]) for k in ("full", "lead"))
    val, test = (d["additional"]["truth"][s] for s in ("val", "test"))
    ids = d["origins"]["test"]
    statement = (
        f"Among the {old:,} remaining Top test jets, {test:,} more signal jets share their exact stored "
        f"generator-level top four-momentum with an earlier row. The first occurrence was in training "
        f"for {ids['train']:,}, validation for {ids['val']:,} and test for {ids['test']:,}. "
        f"There are also {val:,} additional validation matches. "
        f"The stricter filter leaves {new:,} test jets. "
    )
    if d["same_groups"]:
        statement += "The leading one and three particles gave the same groups as complete inputs. "
    return statement + (
        "Shared truth momentum suggests possible dependence. It cannot identify an event with certainty. "
        "The networks never received these truth fields. Removing only signal jets also changes class balance."
    )


def conclusion(d):
    """A comparison change must depend on the recovered directions, including ties."""
    p = d["panels"]
    if any("values" not in p[k] for k in KEYS):
        return "Some policies have insufficient observations. See the table below."
    metrics = [p[k]["values"] for k in KEYS]
    ok = all(v["M2v3"]["nll"] < v[b]["nll"] and v["M2v3"]["roc_auc"] > v[b]["roc_auc"]
             for v in metrics for b in ("B1", "B2"))
    if ok:
        return "M2v3 keeps lower raw loss and higher AUC than B1 and B2 under every policy."
    return "The direction of the M2v3 advantage over B1 and B2 is not consistent across the policies."


def compact(d):
    """Keep the original filtered comparison directly above this additional check."""
    panel = d["panels"]["lead"]
    if "values" not in panel:
        return finding(d) + " Insufficient retained rows for comparison."
    points = panel["values"]
    lo, hi = panel["paired"]["B2"]["ci95"]
    return (
        "**Shared generator-level momentum.** " + finding(d) + "\n\n"
        + conclusion(d) + " Here are the strictest results on identical rows. Only the raw loss "
        "has a paired 95% range here, using a class-stratified normal approximation for fixed "
        "fits. The other changes are descriptive. [All masks and baselines](reports/reviews/top-source-overlap.md)\n\n"
        + scored_rows(points["M2v3"], points["B2"], label("M2v3"), label("B2"),
                      {"nll": {"ci95_low": lo, "ci95_high": hi}})
    )


def coverage(d):
    """Show the denominator and truth eligibility, by class including backgrounds."""
    rows = []
    for split in SPLITS:
        r = d["coverage"][split]
        for c in (0, 1):
            rows.append([
                split, ("QCD", "Top")[c], f"{r['classes'][c]:,}", ", ".join(sorted(r["ttv"])),
                *(f"{r[k][c]:,}" for k in ("nonzero_truth", "available", "wrong_lead", "wrong_three")),
            ])
    return table(["Split", "Class", "Rows", "File ttv", "Nonzero tuple", "Eligible truth",
                  "First differs", "First three differ"], rows)


def grouping(d):
    """Keys are not cumulative for this inventory."""
    columns = ("train_repeats", "val_repeats", "test_repeats", "train_val", "train_test",
               "val_test", "train_extra", "val_extra", "test_extra", "conflicting_keys")
    return table(
        ["Key", "Train repeats", "Val repeats", "Test repeats", "Train → val", "Train → test", "Val → test",
         "Extra train", "Extra val", "Extra test", "Mixed"],
        ([NAMES[k], *(f"{d['groups'][k][col]:,}" for col in columns)] for k in KEYS),
    ) + (
        f"\n\nAmong eligible signal rows there were {d['distinct']:,} distinct truth tuples. "
        f"The largest group contained {d['max_group']:,} rows. "
        "Splitting the additional truth matches by the file of first occurrence gives disjoint counts.\n\n"
    ) + table(
        ["Later file", "First in training", "First in validation", "First in test"],
        ([s, *(f"{d['origins'][s][t]:,}" for t in SPLITS)] for s in SPLITS),
    )


def policy(key):
    return NAMES[key] if key == "full" else "+ " + NAMES[key]


def policies(d):
    return table(
        ["Filter in order", "Extra train", "Extra val", "Extra test", "QCD kept (test)", "Top kept (test)", "Test total"],
        ([policy(k), *(f"{d['additional'][k][s]:,}" for s in SPLITS),
          *(f"{x:,}" for x in d["panels"][k]["class_counts"]), f"{sum(d['panels'][k]['class_counts']):,}"]
         for k in KEYS),
    )


def contrasts(d):
    """Give single-model scores and the associated difference, preserving each policy."""
    rows = []
    for k in KEYS:
        p = d["panels"][k]
        if "values" not in p:
            rows.append([policy(k), "Insufficient observations", *(["—"]*8)])
            continue
        for key in ("M2v3", "B2", "B1", "M2v2", "C2"):
            v, r = p["values"][key], p["paired"].get(key)
            rows.append([
                policy(k), label(key), f"{v['nll']:.6f}", f"{v['accuracy']:.3%}", f"{v['roc_auc']:.6f}",
                f"{v['r50']:.2f}", f"{v['r30']:.2f}",
                f"{r['estimate']:+.6f}" if r else "Reference", f"{r['se']:.6f}" if r else "—",
                " to ".join(f"{bound:+.6f}" for bound in r["ci95"]) if r else "—",
            ])
    return table(["Filter", "Model", "NLL ↓", "Accuracy ↑", "AUC ↑", "R50 ↑", "R30 ↑",
                  "M2v3 − model NLL", "SE", "Conditional 95% interval"], rows)


def manuscript(d):
    """Place truth-based sensitivity alongside the original sample definition."""
    from .manuscript import tabular

    raw = d["panels"]["lead"]
    tabular(
        "source_keys", "lrrrrrr",
        ["Exact key", "Train repeats", "Train to val", "Train to test", "Val to test", "Val extra", "Test extra"],
        [[NAMES[key], *(f"{d['groups'][key][k]:,}" for k in (
            "train_repeats", "train_val", "train_test", "val_test", "val_extra", "test_extra"
        ))] for key in KEYS],
    )
    text = [
        r"\clearpage\section{Do distinct jets share simulated top momenta?}\label{sec:truth}",
        r"After the whole-input analysis, we \repo{reports/reviews/top-source-plan.md}{specified} "
        r"additional post hoc checks. The \href{https://zenodo.org/records/2603256}{Top data} include "
        r"the generated top's four-momentum. We compared the entire tuple exactly at stored precision, "
        r"using only positive-energy signal rows. We separately compared the four-vectors of the leading "
        r"particle and leading three particles, ordered by decreasing transverse momentum. The split "
        r"flag and table index cannot establish event identity.",
        r"\results{source_keys}{The first row uses the whole unordered set of constituent four-vectors. "
        r"Each cross-file column counts later rows matching any earlier row in that file pair. "
        r"Extra counts are later copies that survived the first row's filter. Columns can overlap.}{\footnotesize}",
        r"\textbf{Residual overlap.} " + finding(d),
        r"\textbf{Filter.} We retain the first occurrence of every eligible key in training, validation, "
        r"test order. Any earlier match excludes a row, even when the earlier row was removed for "
        r"another reason. We re-score the saved test outputs on the intersection. No checkpoint or "
        r"temperature is refitted.",
    ]
    if "values" in raw:
        rows = []
        for key in ("M2v3", "B2", "B1", "M2v2", "C2"):
            v, r = raw["values"][key], raw["paired"].get(key)
            rows.append([
                key, f"{v['nll']:.6f}", f"{v['accuracy']:.6f}", f"{v['roc_auc']:.6f}",
                f"{v['r50']:.2f}", f"{v['r30']:.2f}",
                (rf"${r['estimate']:+.6f}\ [{r['ci95'][0]:+.6f},{r['ci95'][1]:+.6f}]$" if r else "Reference"),
            ])
        tabular(
            "source_scores", "lrrrrrr",
            ["Model", "NLL", "Accuracy", "AUC", "R50", "R30", r"M2v3 minus model NLL [95\%]"], rows,
        )
        text.append(
            r"\results{source_scores}{Raw scores after all the additional exclusions. Paired loss intervals "
            r"are class-stratified pointwise normal approximations conditional on the fitted models and "
            r"class counts. They assume independent jets within class. Other measures are descriptive.}"
            r"{\footnotesize}"
        )
    text += [
        conclusion(d) + " The comparison cannot rule out dependence beyond these matches. The original "
        r"training and validation exposure remains. See \repo{reports/reviews/top-source-overlap.md}"
        r"{all exclusion policies} and the \repo{scripts/verify_truth_groups.py}{independent verification}.",
    ]
    return "\n\n".join(text)


def render(d):
    """Regenerate the whole source inventory from the public indices."""
    update(ROOT/"reports/reviews/top-source-overlap.md", {
        "conclusion": finding(d)+" "+conclusion(d), "coverage": coverage(d),
        "groups": grouping(d), "masks": policies(d), "comparisons": contrasts(d),
    })
