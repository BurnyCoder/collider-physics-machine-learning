"""Place both common panels and the four matched arms side by side."""

from statistics import fmean

from collider_ml.evaluation.factorial import CODES

from .early import EFFECT, signed
from .early_comparisons import DISPLAY, side_by_side
from .tables import table


def direction_limit(d):
    """Apply the prespecified restriction even after a favorable primary sign test."""
    rows = d.get("sensitivity", {}).get("contrasts", {})
    if not rows:
        return ""
    changed = [EFFECT[k].lower() for k, item in rows.items() if item["changed_mean"]]
    if changed:
        return (
            "The mean changes sign after exclusion for " + ", ".join(changed)
            + ". Interpret the corresponding primary direction on the original panel only."
        )
    return "No mean changes sign on the stricter panel. This does not establish equivalence."


def counts(d):
    """Keep class balance visible. There is no analogous identity for background."""
    x = d["sensitivity"]["exposure"]
    before, after = x["original"], x["kept"]
    return (
        f"Original panel {sum(before):,} jets ({before[0]:,} QCD, {before[1]:,} top). "
        f"Stricter panel {sum(after):,} jets ({after[0]:,} QCD, {after[1]:,} top). "
        f"We drop {x['removed_train']:,} signal jets matching a stored top four-momentum in training "
        f"and {x['removed_val']:,} first seen in earlier validation rows. "
        "Only signal has this key. Difficulty and class balance can change."
    )


def comparison(d, *, means):
    """Show each loss with its same-mask reference. No matching across settings or seeds."""
    x = d["sensitivity"]
    if min(x["exposure"]["kept"]) < 2:
        return "Too few retained observations in at least one class to assess this subset."
    n = d["analysis"]["complete_blocks"]
    if means and not n:
        return "Means require a complete seed block."
    cells = {(r["seed"], r["arm"]): r for r in x["cells"]}
    rows = []
    for index in [None] if means else d["seeds"]:
        for key, name in (("full", "Original"), ("retained", "Stricter")):
            if means:
                points = {k: fmean(cells[s, k][key] for s in d["seeds"][:n]) for k in CODES}
            else:
                name = f"{index} · {name}"
                points = {k: cells[index, k][key] for k in CODES if (index, k) in cells}
            rows.append([name, *side_by_side(points, "nll")])
    return table(["Loss ↓", *DISPLAY], rows)


def compact(d):
    """Keep the original estimand and the additional descriptive analysis separate."""
    text = (
        "**Do the comparisons change if we exclude repeated signal momenta?** "
        + counts(d) + " We re-score the same predictions without refitting. "
        "[Subset and per-seed results](reports/reviews/early-factorial.md#repeated-signal-momenta)"
    )
    parts = [text]
    if d["analysis"]["complete_blocks"]:
        parts += [
            "Mean loss over the same complete blocks, with differences from our control in parentheses.",
            comparison(d, means=True), direction_limit(d),
        ]
    return "\n\n".join(x for x in parts if x)


def paired(d):
    """Each available arm and all paired effects with no new hypothesis tests."""
    parts = [
        "Raw loss in nats per jet. Parentheses are within-row differences from our control. "
        "Bold marks a lowest loss in a complete row with unequal results.",
        comparison(d, means=False),
    ]
    rows = d["sensitivity"]["contrasts"]
    if rows:
        n = d["analysis"]["complete_blocks"]
        parts += [
            "Paired effects in nats per jet over complete seed blocks. Each entry gives the original "
            "effect followed by the effect on the stricter subset.",
            table(["Seed", *(EFFECT[k] for k in rows)], (
                [s, *(signed(r["full"][i])+" / "+signed(r["retained"][i]) for r in rows.values())]
                for i, s in enumerate(d["seeds"][:n])
            )),
            table(["Contrast", "Original mean", "Stricter mean", "Seed signs changed", "Mean sign changed"],
                  ([EFFECT[k], signed(r["full_mean"]), signed(r["retained_mean"]), f"{r['changes']}/{n}",
                    "Yes" if r["changed_mean"] else "No"] for k, r in rows.items())),
            direction_limit(d),
        ]
    return "\n\n".join(parts)


def report(d):
    """Relate the common exclusion to the samples actually seen in each block."""
    x = d["sensitivity"]["exposure"]
    return "\n\n".join([
        counts(d),
        "The first count below is the number of extra copies within that seed's training order. "
        "The second counts original validation jets with a truth match among those sampled rows. "
        "The common exclusion also covers earlier source rows outside the samples. "
        "It leaves the training orders unchanged.",
        table(["Training seed", "Extra signal copies within order", "Validation jets matching order"],
              ([r["seed"], r["train_repeats"], r["shared"]] for r in x["seeds"])),
        paired(d),
    ])
