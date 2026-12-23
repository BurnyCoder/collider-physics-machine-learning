"""Show seed-level losses and the prespecified tests only after complete validation."""

from collider_ml.evaluation.factorial import CODES
from collider_ml.evaluation.factorial_estimates import PRIMARY

from .early import EFFECT


def blocked_training(d):
    """Include pending arms and keep conditional jet intervals separate from seed tests."""
    from .manuscript import tabular

    rows, a, panel = d["records"], d["analysis"], d["panel"]
    source = panel["source"]
    lines = [
        r"\clearpage\section{Early Top learning with and without each component}\label{sec:early}",
        r"\begingroup\small\setlength{\parskip}{3pt}"
        r"The \repo{reports/reviews/early-factorial-plan.md}{post hoc protocol} fixed a "
        r"\href{https://www.itl.nist.gov/div898/handbook/pri/section3/pri3331.htm}{two-factor design} "
        r"before these fits. Within each seed, the M2v3 variants share starting tensors and the order of "
        rf"{d['visits']:,} distinct jets drawn from {panel['eligible']:,} retained training rows. "
        r"The extra scalar--vector coupling ($C$) and the additional pair bias ($P$) are multiplied by "
        r"zero or one throughout. Effective capacity varies.",
        rf"At update {d['steps']:,} we measure mean raw log loss $L_{{CP}}$ on the same {source['size']:,} "
        rf"validation jets, starting at index {source['start']:,} and excluding training matches and repeats. "
        r"We predict lower loss for each component averaged equally over settings of the other. "
        r"The interaction is the full difference of differences.",
        r"\[D_C=(L_{10}-L_{00}+L_{11}-L_{01})/2,\quad D_P=(L_{01}-L_{00}+L_{11}-L_{10})/2,"
        r"\quad D_{CP}=L_{11}-L_{10}-L_{01}+L_{00}.\]",
    ]
    data = {(r["seed"], r["arm"]): f"{r['values']['nll']:.6f}" for r in rows}
    tabular(
        "early_seeds", "rlrrrr", ["Block", "Seed", "Both", "Neither", "Coupling only", "Pair bias only"],
        [[str(i+1), str(seed), *(data.get((seed, k), "---") for k in CODES)] for i, seed in enumerate(d["seeds"])],
    )
    lines.append(
        rf"\results{{early_seeds}}{{Raw validation loss in nats per jet. {len(rows)} of {d['total']} fits "
        r"complete. A dash indicates a pending run.}{\footnotesize}"
    )
    if rows:
        lines.append(
            r"\plot{early_top}{Unsmoothed training traces at sampled updates and one validation loss per fit "
            r"on a separate shared scale. Seed blocks appear in the order above.}{early}"
        )
    if a["tests"]:
        lines += decisions(a)
    else:
        lines.append(
            rf"There are {a['complete_blocks']} complete seed blocks. We withhold formal tests until all "
            rf"{len(d['seeds'])} blocks are complete. No early validation score selects a model."
        )
    lines.append(
        r"This \repo{reports/reviews/early-factorial.md}{early comparison} on development data cannot "
        r"establish gains after full training or resolve the original hypotheses.\par\endgroup"
    )
    return "\n".join(lines)


def decisions(analysis):
    """The sign test concerns direction. The mean is a separate consistency requirement."""
    from .manuscript import tabular

    rows = []
    tests = analysis["tests"]
    for k in PRIMARY:
        test, contrast = tests[k], analysis["contrasts"][k]
        lo, hi = contrast["jet"]["ci95"]
        rows.append([
            EFFECT[k], f"${contrast['mean']:+.6f}$", f"{contrast['sd']:.6f}",
            f"$[{lo:+.6f},{hi:+.6f}]$", f"{test['negative']}/{test['nonzero']}",
            f"{test['p_holm']:.4g}", test["direction"] or "unresolved",
        ])
    tabular(
        "early_effects", "lrrrrrl",
        ["Contrast", "Mean", "Seed SD", r"Jet 95\% interval", "Negative", r"Holm $p$", "Direction"], rows,
    )
    contradicted = [EFFECT[k].lower() for k in ("C", "P") if tests[k]["contradicts"]]
    return [
        r"\results{early_effects}{Paired loss differences. A negative main effect favors enabling the component. "
        r"The interaction measures how much the effect of coupling changes when pair bias is on.}{\footnotesize}",
        r"Two-sided exact sign tests count negative differences among non-tied seeds. Direction requires "
        r"Holm $p<0.05$ across three tests and agreement with the mean. Power is low. "
        r"The pointwise jet intervals use class-stratified standard errors after averaging each jet's "
        r"contrast across seeds. They condition on these fits.",
        ("The mean contradicts the predicted decrease for " + " and ".join(contradicted) + ".")
        if contradicted else "Both observed mean changes have the predicted negative sign.",
    ]
