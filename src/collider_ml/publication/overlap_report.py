"""Report empirical performance on training matches and the negative-control diagnostic."""

from .data import REPO, ROOT, write
from .tables import table

MODELS = ("M2v3", "B2", "B1", "M2v2", "C2")
BASELINES = ("B2", "B1")
SETS = {
    "matched": "Matching training", "other": "No training match",
    "standardized": "No match, original mix", "full": "Full test",
}
WINDOWS = {"first": "First half", "second": "Second half", "used": "Either half", "unused": "Unused"}


def matched_count(d):
    return sum(c["n_match"] for c in d["test"]["values"]["M2v3"]["loss"]["classes"])


def compact(d):
    """Keep the original and standardized contrasts adjacent, with their denominators."""
    t = d["test"]
    rows = []
    for field, name in SETS.items():
        rows.append([
            name, *(f"{t['values'][k]['loss'][field]:.6f}" for k in ("M2v3", "B2", "B1")),
            *(f"{t['paired'][k]['loss'][field]:+.6f}" for k in BASELINES),
        ])
    return "\n\n".join([
        "#### How much of the loss gap comes from repeated training inputs?",
        f"Exactly {matched_count(d):,} Top test jets match a complete training input. "
        "Lower raw log loss is better. Each difference subtracts the indicated prior baseline "
        "from M2v3. Negative values favor our model. To restore the original class mix, "
        "weight each unmatched class by its share of the full test sample.",
        table(["Test rows", "M2v3", "B2", "B1", "Δ vs B2", "Δ vs B1"], rows),
        f"Including training matches changes the M2v3 minus B2 gap by "
        f"{t['paired']['B2']['loss']['difference']:+.7f} and the M2v3 minus B1 gap by "
        f"{t['paired']['B1']['loss']['difference']:+.7f} nats per jet at that class mix. "
        "The advantage remains with training matches removed. This comparison still includes "
        "validation matches and within-test copies. It cannot undo exposure during training "
        "or selection. [Class breakdown and label controls](reports/reviews/overlap-loss.md)",
    ])


def finding(d):
    """Use the consumed/unused contrast fixed before calculating these coefficients."""
    x = d["test"]["paired"]["B2"]["loss"]
    v = d["validation"]
    used, unused = (v["groups"][j] for j in ("used", "unused"))
    a, b = (s["states"][-1] for s in (used, unused))
    return (
        f"M2v3 minus B2 log loss was {x['full']:+.7f} nats per jet overall and "
        f"{x['standardized']:+.7f} after removing {matched_count(d):,} training matches "
        "and restoring the original class proportions. This small change measures the direct "
        "contribution of these test rows. It cannot estimate a retraining effect. "
        f"Separately, among {v['matching']['kept']:,} validation inputs shared with training, "
        f"the assigned-label slope at the fixed endpoint was {a['estimate']:+.6f} percentage points "
        f"on {used['n']:,} consumed matches versus {b['estimate']:+.6f} on {unused['n']:,} unused ones. "
        f"Omitting one fit at a time gives {min(a['omit']):+.6f} to {max(a['omit']):+.6f} "
        "for consumed matches. These results do not establish memorization or rule out leakage."
    )


def scores(t, metric):
    """Show the class arithmetic as well as the pooled and standardized quantities."""
    items = [(k, t["values"][k][metric]) for k in MODELS]
    items += [(f"M2v3 − {k}", t["paired"][k][metric]) for k in BASELINES]
    classes = table(
        ["Model or pair", "Class", "Matches", "Mean", "Others", "Mean", "Contribution"], (
            [k, name, f"{c['n_match']:,}", f"{c['matched']:.7f}", f"{c['n_other']:,}",
             f"{c['other']:.7f}", f"{c['contribution']:+.8f}"]
            for k, item in items
            for name, c in zip(("QCD", "Top"), item["classes"], strict=True)
        ),
    )
    pooled = table(["Model or pair", *SETS.values(), "Full − original mix"], (
        [k, *(f"{v[field]:.7f}" for field in SETS), f"{v['difference']:+.8f}"] for k, v in items
    ))
    return pooled + "\n\n" + classes


def coefficients(v):
    """Preserve each sensitivity rather than reporting the most favorable omitted fit."""
    return table(
        ["Matches consumed", "Jets", "Step", "All fits", *(f"Omit {s}" for s in v["seeds"])],
        ([name, group["n"], f"{step:,}", f"{r['estimate']:+.6f}", *(f"{x:+.6f}" for x in r["omit"])]
         for k, name in WINDOWS.items() for group in [v["groups"][k]]
         for step, r in zip(v["steps"], group["states"], strict=True)),
    )


def render(d):
    t, v = d["test"], d["validation"]
    counts = v["matching"]
    text = [
        "# Performance on repeated Top inputs",
        f"Post hoc [plan](overlap-loss-plan.md) [published before these calculations]"
        f"({REPO}/commit/cd2b84b). Overall results, filtered scores, validation selection and "
        "control histories were already known. [Frozen output](../../results/_overlap_loss.json) · "
        "[Source groups](top-source-overlap.md) · [Validation control design](validation-control-protocol.md)",
        finding(d),
        "## Test rows shared with training",
        "We compare matches on the full unordered constituent set with all other test rows. "
        "The second group can still contain validation matches and within-test repeats. This is "
        "a different question from removing [all identified overlaps](top-source-overlap.md). "
        "Matching inputs may differ systematically in difficulty. "
        "[Barz and Denzler §§3–5](https://arxiv.org/abs/1902.00423) examine a related concern in image data.",
        "Within each sample we keep every model on identical rows. Multiply each within-class mean "
        "on unmatched rows by that class’s original test fraction and sum. This is "
        "[direct standardization](https://online.stat.psu.edu/stat507/Lesson04). Each class "
        "contributes its matched mean minus its unmatched mean, multiplied by its number of "
        "matches divided by the full test size. The sum equals full minus standardized. "
        "All quantities here use simulation labels. Rows for pairs subtract the second model.",
        "### Raw log loss in nats per jet, lower is better", scores(t, "loss"),
        table(["Pair", "Rows", "Loss difference", "SE", "Conditional 95% range"], (
            [f"M2v3 − {k}", SETS[field], f"{r['estimate']:+.7f}", f"{r['se']:.7f}",
             f"[{r['ci95'][0]:+.7f}, {r['ci95'][1]:+.7f}]"]
            for k in BASELINES for field in ("matched", "other") for r in [t["paired"][k][field]]
        )),
        "The [standard error](ablation-plan.md) and normal ranges treat the model pair and class counts "
        "as fixed. These pointwise ranges assume independence within classes. Shared simulation events "
        "could make them too narrow. No significance decision follows.",
        "### Accuracy as a fraction, higher is better", scores(t, "accuracy"),
        "## Are validation scores aligned with assigned training labels?",
        f"The first {v['size']:,} validation jets (panel A) contained {counts['shared']:,} "
        f"complete training matches. We excluded {counts['ambiguous']:,} with multiple training "
        f"copies and {counts['repeated']:,} later validation copies. Panel B had {counts['b_matches']} "
        f"training matches. The {len(v['seeds'])} runs sharing training seed {v['seed']} have "
        "identical starting predictions and row order. Their training-label permutations differ. "
        "Only some matching training rows entered updates. Each half ends at a validation checkpoint. "
        "The other runs use one common assignment, so the assigned class cannot vary within input.",
        "For each subset and state regress the predicted Top probability in percentage points on "
        "the binary class assigned to the matching training row. Include an intercept for each input "
        "and each fit, so consistently easy jets and shifts common to a fit are accounted for. "
        "In this balanced panel subtract the row and column means from each matrix and add back "
        "the grand mean. Divide the sum of products of these residuals by the sum of squared "
        "assignment residuals. See [two-way fixed effects, §7.6](https://metrics.svenotto.com/section07.html). "
        "Positive slopes indicate higher scores with a positive assigned target. Columns name "
        "the permutation seed omitted, with the full fit set first.",
        coefficients(v),
        "The final consumed coefficient is slightly negative, below the unused coefficient. "
        "Its sign changes when omitting one fit. There is no stable positive alignment here. "
        "The second-half labels could not yet have been used as targets at the midpoint. "
        "They nevertheless have a nonzero midpoint association. A permutation changes the entire "
        "training assignment and outcomes share the same fitted networks. These small contrasts "
        "cannot isolate one target or measure [leave-one-out memorization](https://arxiv.org/abs/2008.03703). "
        "No confidence interval treats these observations as independent. This does not rescue the "
        "[historical control](validation-controls.md) or establish its original sample order.",
        "## Verification",
        "[The primary calculation](../../src/collider_ml/evaluation/overlap_records.py) checks "
        "digests, global first occurrences, label consistency, verification masks, consumed indices "
        "and targets. [The independent program](../../scripts/verify_overlap_loss.py) instead uses "
        "two-column [log softmax](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_softmax.html), "
        "row weights, a separate matching loop and [least squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lstsq.html) "
        "with explicit indicator columns. [Reproduction steps](../../docs/reproducibility.md).",
    ]
    write(ROOT/"reports/reviews/overlap-loss.md", "\n\n".join(text))




def manuscript(d):
    """Distinguish training matches from matches to other splits."""
    from .manuscript import tabular

    t, v = d["test"], d["validation"]
    tabular("matched_loss", "lrrrrr", ["Test sample", *MODELS[:3], "Ours $-$ B2", "Ours $-$ B1"], [
        [name, *(f"{t['values'][k]['loss'][field]:.7f}" for k in MODELS[:3]),
         *(f"{t['paired'][k]['loss'][field]:+.7f}" for k in BASELINES)]
        for field, name in SETS.items()
    ])
    tabular("matched_control", "lrrrr", ["Exposure", "Inputs", *(f"Step {s:,}" for s in v["steps"])], [
        [name, str(v["groups"][k]["n"]), *(f"{x['estimate']:+.6f}" for x in v["groups"][k]["states"])]
        for k, name in WINDOWS.items()
    ])
    return "\n\n".join([
        r"\clearpage\section{Contribution of repeated inputs to the Top comparison}",
        r"We \repo{reports/reviews/overlap-loss-plan.md}{specified} two post hoc checks on "
        r"stored predictions. The model weights, decisions and splits remain fixed. A match "
        r"uses all constituent four-vectors, independent of order. Unmatched rows here can "
        r"still match validation or repeat within test. The additional filters in "
        r"Appendix~\ref{sec:truth} address a different question.",
        r"\textbf{Test composition.} For class $c$ with $n_c$ test rows and $m_c$ matches, let "
        r"$M_c,U_c$ denote mean paired loss differences on matches and other rows. If "
        r"$N=\sum_c n_c$, the empirical difference minus the unmatched difference standardized "
        r"to the full class mix is $\sum_c(m_c/N)(M_c-U_c)$. This identity does not require "
        r"exchangeability. It leaves any selection bias and differences in difficulty intact.",
        r"\results{matched_loss}{Raw log loss on identical rows. Ours is M2v3. Negative "
        r"differences favor M2v3 over the two local fits of the prior architecture. Original "
        r"mix restores the full test proportions of signal and background.}{\footnotesize}",
        r"\textbf{Control on shared inputs.} In the "
        + str(len(v["seeds"])) + r" shuffled-label fits with common seed "
        + str(v["seed"]) + r", match each eligible validation input $i$ to a unique training "
        r"index. Let $q_{ij}$ be its assigned training class in fit $j$. Regress the validation "
        r"probability in percentage points on $q_{ij}$ with input and fit indicators. The "
        r"coefficient captures alignment after removing both additive offsets. We used the "
        r"actual training order to separate inputs used in the first half, second half or "
        r"neither. Many labels change jointly under a permutation. There is no single-label "
        r"intervention or independent trial per prediction.",
        r"\results{matched_control}{Assigned-label coefficients at each saved state on validation "
        r"panel A. Either half pools the first two rows. Unused rows are a negative control. "
        r"No train inputs matched panel B.}{\footnotesize}",
        r"\textbf{Interpretation.} " + finding(d)
        + r" \repo{reports/reviews/overlap-loss.md}{Class contributions, sensitivity and independent checks}.",
    ])
