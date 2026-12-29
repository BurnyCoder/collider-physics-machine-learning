"""Show each early Top run beside its own same-seed reference, even during fitting."""

from statistics import fmean

from collider_ml.evaluation.factorial import CODES

from .attribution import FIELDS, HIGHER
from .head_to_head import value
from .tables import table

# Every arm uses our masked implementation. No row represents an independent
# training run of the published backbone. See reports/reviews/early-factorial-plan.md.
LABELS = {
    "11": "11 both (ours)", "00": "00 neither (our control)",
    "10": "10 coupling (ours)", "01": "01 pair bias (ours)",
}
DISPLAY = tuple(LABELS[k] for k in CODES)


def by_seed(d):
    """Preserve the fixed order while rejecting duplicate or unassigned observations."""
    groups = {s: {} for s in d["seeds"]}
    for r in d["records"]:
        key, seed = r["arm"], r["seed"]
        if seed not in groups or key not in CODES or key in groups[seed]:
            raise ValueError("Unplanned or repeated seed and component combination")
        groups[seed][key] = r
    return groups


def side_by_side(points, key):
    """Compare against 00 within the same row. Bold the best only with all arms present."""
    best = None
    if len(points) == len(CODES) and len(set(points.values())) > 1:
        best = (max if key in HIGHER else min)(points.values())
    result = []
    for arm in CODES:
        if arm not in points:
            result.append("Pending")
            continue
        x = points[arm]
        display = value(x, key)
        if x == best:
            display = f"**{display}**"
        if arm != "00" and "00" in points:
            delta = x - points["00"]
            change = value(delta, key, True).replace("-", "−") if delta else "Equal"
            display += f"<br>({change})"
        result.append(display)
    return result


def matched(d):
    """Keep the original single validation endpoints distinct from the main test scores."""
    return table(
        ["Seed · loss ↓", *DISPLAY],
        ([seed, *side_by_side({k: r["values"]["nll"] for k, r in arms.items()}, "nll")]
         for seed, arms in by_seed(d).items()),
    )


def mean_scores(d):
    """Average equally over seeds that have all four settings, never over a different cohort."""
    blocks = [arms for arms in by_seed(d).values() if set(arms) == set(CODES)]
    if len(blocks) != d["analysis"]["complete_blocks"]:
        raise ValueError("Different numbers of complete seed blocks in the two analyses")
    if not blocks:
        return ""
    rows = []
    for k in ("nll", "accuracy", "roc_auc", "r50", "r30", "ece_raw", "seconds"):
        arrow = "↑" if k in HIGHER else "↓"
        means = {
            arm: fmean(b[arm]["seconds"] if k == "seconds" else b[arm]["values"][k] for b in blocks)
            for arm in CODES
        }
        rows.append([f"{FIELDS[k]} {arrow}", *side_by_side(means, k)])
    return table(["Mean", *DISPLAY], rows)


def joint_wins(d):
    """Count strict within-seed improvements separately from the factorial interaction."""
    complete = [b for b in by_seed(d).values() if set(b) == set(CODES)]
    if len(complete) != d["analysis"]["complete_blocks"]:
        raise ValueError("Mismatched complete seed count")
    return sum(b["11"]["values"]["nll"] < b["00"]["values"]["nll"] for b in complete)


def summary(d):
    """State the paired point result separately from the sign tests of individual components."""
    from .early_sensitivity import direction_limit

    n = d["analysis"]["complete_blocks"]
    intro = (
        f"**Early Top training.** {len(d['records'])}/{d['total']} fits at {d['steps']:,} updates. "
    )
    more = "[Matched validation scores and tests](#early-top-training-in-matched-seed-blocks)"
    if not n:
        return intro + "No seed has all four settings yet. " + more
    blocks = [arms for arms in by_seed(d).values() if set(arms) == set(CODES)]
    a, b = [fmean(r[k]["values"]["nll"] for r in blocks) for k in ("11", "00")]
    direction = "the same mean validation loss as"
    if a != b:
        direction = ("lower" if a < b else "higher") + " mean validation loss than"
    return (
        intro + f"Over {n} complete seed {'block' if n == 1 else 'blocks'}, enabling both additions "
        f"(ours) gave {direction} our same-width control with both off "
        f"({value(a, 'nll')} vs {value(b, 'nll')} nats per jet). "
        f"Both together beat neither in {joint_wins(d)}/{n} blocks. This comparison differs "
        "from the interaction, which measures how the effect of one addition depends on the other. "
        + (direction_limit(d) + " " if d["sensitivity"]["contrasts"] else "") + more
    )


def readme(d):
    """Set the correct comparator and spell out what the differences measure."""
    from .early_sensitivity import compact

    sections = [
        "We modified [Petitjean et al.’s L-GATr-slim](https://arxiv.org/abs/2512.17011) for M2v3. "
        "Can it learn a substitute if a component is unavailable throughout training? In our "
        "[matched fits](reports/reviews/early-factorial-plan.md) the first digit turns our extra "
        "scalar–vector coupling on or off. The second does the same for our pair bias. "
        "Our control (00) masks both additions in the same code. It retains their parameter arrays "
        "and differs from a standalone fit of the prior architecture.",
        f"Within a seed all fits start from the same weights and see the same {d['visits']:,} training "
        f"jets in the same order. At update {d['steps']:,} we measure raw log loss on the same "
        f"{d['panel']['source']['size']:,} validation jets. Lower is better. Parentheses show changes "
        "from our control (00) in the same row. A negative change in loss favors the additions. "
        "Bold marks the best point estimate in a complete row with unequal results.",
        matched(d),
    ]
    means = mean_scores(d)
    if means:
        sections += [
            f"Means over {d['analysis']['complete_blocks']} complete seed blocks only. Arrows mark the "
            "preferred direction. Accuracy changes are percentage points. Time includes loading through "
            "the validation endpoint. Only raw log loss enters the planned tests.",
            means,
        ]
    sections.append(compact(d))
    sections.append(
        "The tests compare each of our additions with it disabled, averaging equally over the two "
        "settings of the other. The interaction measures how much the effect of our coupling changes "
        "when our pair bias is on. The simple differences from our control above are descriptive. "
        "[All fits, effects and limitations](reports/reviews/early-factorial.md) · "
        "[Run matrix](reports/runs.md#early-top-training-in-matched-seed-blocks)"
    )
    return "\n\n".join(sections)
