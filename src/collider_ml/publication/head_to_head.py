"""Show both values and the sign of each comparison beside the uncertainty."""

from .attribution import FIELDS, HIGHER, SLIM, label
from .data import METRICS, ROOT, update
from .tables import table


def direction(lo, hi, key):
    """Refer to the interval only. ECE spread is not used to select a winner."""
    if key.startswith("ece_"):
        return "Descriptive"
    if lo <= 0 <= hi:
        return "Unresolved"
    return "Ours" if (lo > 0) == (key in HIGHER) else "Comparator"


def value(x, k, signed=False):
    """Use percentage points for accuracy differences and fractions for other rates."""
    digits, unit = (2 if k in ("r50", "r30") else 6), ""
    if k == "accuracy":
        x, digits, unit = 100*x, 3, " pp" if signed else "%"
    if k == "seconds":
        x, digits, unit = x/3600, 3, " h"
    # A tiny nonzero endpoint can determine whether a range contains zero.
    spec = ".2e" if x and round(x, digits) == 0 else f".{digits}f"
    return format(x, ("+" if signed else "") + spec) + unit


def advantage(a, b, k):
    """Point direction uses full precision. A tie must not inherit a preferred orientation."""
    if a == b:
        return "Equal"
    return "Ours" if (a > b) == (k in HIGHER) else "Comparator"


def scored_rows(a, b, left, right, intervals, count=None):
    """Higher is favorable for discrimination and lower for error, loss and recorded time."""
    rows = []
    for key, name in FIELDS.items():
        if key not in a:
            continue
        x, y = a[key], b[key]
        better = advantage(x, y, key)
        first, second = value(x, key), value(y, key)
        if better == "Ours":
            first = f"**{first}**"
        if better == "Comparator":
            second = f"**{second}**"
        bounds, claim = "—", "Descriptive"
        reference = intervals.get(key)
        if reference:
            lo, hi = reference["ci95_low"], reference["ci95_high"]
            bounds = f"[{value(lo, key, True)}, {value(hi, key, True)}]"
            claim = direction(lo, hi, key)
            if "larger" in reference:
                lo, hi = reference["larger"]
                bounds += f"<br>{count:,} draws [{value(lo, key, True)}, {value(hi, key, True)}]"
                claim += "<br>" + direction(lo, hi, key)
        def identify(s):
            return {"Ours": left, "Comparator": right}.get(s, s)
        arrow = "↑" if key in HIGHER else "↓"
        rows.append([f"{name} {arrow}", first, second, value(x-y, key, True), bounds,
                     "<br>".join(map(identify, claim.split("<br>")))])
    return table(["Metric", left, right, "Left − right", "95% paired range", "Range favors"], rows)


def comparison(d, ours, other, panel):
    """Keep resource measures outside the filtered analysis of the same two fitted functions."""
    a, b = [d["runs"][k] for k in (ours, other)]
    fields = d["direct"]["fields"]
    points = [{k: r[panel][k] for k in fields} for r in (a, b)]
    if panel == "full":
        points[0]["seconds"], points[1]["seconds"] = a["seconds"], b["seconds"]
    return scored_rows(*points, label(ours), label(other), d["direct"][panel][f"{ours}-{other}"],
                       d["direct"]["larger_size"])


def qg_comparison(q, external=False):
    """Apply the same convention to evaluation-only changes of simulation."""
    if external:
        s = q["transfer"]["herwig"]
        a, b, contrasts = s["m4a"]["values"], s["slim"]["values"], s["paired"]["intervals"]
    else:
        s = q["comparison"]
        a, b, contrasts = s["m4a"], s["slim"], s["paired"]
    if not METRICS.keys() <= contrasts.keys():
        raise ValueError("Incomplete paired QG comparison")
    return scored_rows(a, b, label("M4a"), SLIM, contrasts)


def key_text(d):
    """Define the comparison once while retaining both simulation sizes where available."""
    a = d["direct"]
    return (
        "**Bold means the better observed value.** The arrows tell you which way is better. "
        "Differences always subtract the right model from the left. Accuracy differences use "
        "percentage points (pp). The final column asks whether a pointwise interval excludes zero. "
        f"The first range uses {a['repeats']:,} paired bootstrap resamples within each class. For rejection "
        f"the second line, where available, uses {a['larger_size']:,} draws on the same panel. "
        "Both condition on fixed weights and temperatures. An unresolved comparison can still have a better point estimate. "
        "The ECE ranges show resampling spread only. Time is elapsed training time."
    )


def main_result(d):
    """Put the closest comparison by parameter count at the beginning of the README."""
    n = d["runs"]["M2v3"]["full_n"]
    return "\n\n".join([
        "## Main Top result against the widened prior baseline",
        f"Both models saw the same {n:,} test jets. Accuracy measures correct decisions and AUC measures ranking. "
        "R50 and R30 measure background rejection at two signal efficiencies. NLL and Brier measure "
        "probability errors. ECE measures binned calibration error. (T) uses validation temperature scaling.",
        key_text(d),
        comparison(d, "M2v3", "B2", "full"),
        "[Raw scores and paired differences](results/_direct.json) · "
        "[Other baselines and both exclusion policies](reports/reviews/direct-comparisons.md) · "
        "[Rejection precision](reports/reviews/precision.md) · [Time](results/_provenance.json)",
    ])


def filtered(d):
    """Keep the original resampling calculation alongside the larger rejection check."""
    from .precision import headline

    r = d["runs"]["M2v3"]
    return "\n\n".join([
        f"From {r['full_n']:,} to {r['filtered_n']:,} Top test jets after excluding matches to "
        "training or validation and keeping one copy of each remaining input. M2v3 and B2 keep "
        "the same fitted weights. The paired ranges use the same procedure as the full sample.",
        comparison(d, "M2v3", "B2", "filtered"),
        "**How much does the number of resamples matter?** " + headline(d) +
        " R30 against B2 and both rejection intervals against B1 still span zero. "
        "[Endpoint precision](reports/reviews/precision.md) · [Exclusion rules](docs/datasets.md)",
    ])


def remaining(d):
    """Include every Top baseline, with the original headline comparison above the figures."""
    parts = []
    for key in d["direct"]["full"]:
        if key == "M2v3-B2":
            continue
        a, b = key.split("-")
        parts += [f"#### {label(a)} against {label(b)}", comparison(d, a, b, "full")]
    return "\n\n".join(parts)


def render(d):
    """Include both panels for all seven contrasts without changing any registered claim."""
    parts = [key_text(d)]
    for key in d["direct"]["full"]:
        a, b = key.split("-")
        parts += [f"### {label(a)} against {label(b)}"]
        for panel, name in (("full", "Full test"), ("filtered", "Filtered test")):
            n = d["runs"][a][panel+"_n"]
            parts += [f"**{name} · {n:,} jets.**", comparison(d, a, b, panel)]
    update(ROOT/"reports/reviews/direct-comparisons.md", {"tables": "\n\n".join(parts)})
