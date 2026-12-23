"""Report contrasts between comparable, fixed validation readouts of simulated jets."""

from .attribution import SLIM, label
from .tables import table

BASIC = {"jet_mass": "Mass", "jet_pt": "Transverse momentum", "jet_eta": "Pseudorapidity", "multiplicity": "Count"}
TAUS = {"tau1": "τ₁", "tau2": "τ₂", "tau3": "τ₃", "tau21": "τ₂/τ₁", "tau32": "τ₃/τ₂"}
TARGET = {**BASIC, **{k: "Local "+v for k, v in TAUS.items()},
          **{"kt_"+k: "FastJet "+v for k, v in TAUS.items()}}
DISPLAY = ("jet_mass", "multiplicity", "tau3", "tau32", "kt_tau32")


def panels(d):
    """Keep the original Top panels separate from the new comparison on Pythia."""
    yield "Top", d["paired_readouts"]
    if "comparison" in d["qg"]:
        yield "QG", d["qg"]["comparison"]["diagnostics"]["readout_comparison"]


def line(k, r):
    """Show both sides of every conditional difference with the same precision."""
    return [
        TARGET[k], f"{r['n']:,}", f"{r['left']:.6f}", f"{r['right']:.6f}",
        f"{r['estimate']:+.6f}", f"[{r['ci95_low']:+.6f}, {r['ci95_high']:+.6f}]",
    ]


def comparisons(task, panel, brief):
    """The compact view uses the same properties as the adjacent control table."""
    for names, values in panel["pairs"].items():
        if brief and names not in ("M2v3-B2", "M4a-slim"):
            continue
        a, b = names.split("-")
        left, right = label(a), SLIM if b == "slim" else label(b)
        if not brief:
            yield f"## {task} · {left} versus {right}"
        columns = [f"{task} · R² ↑", "Jets", left, right, "Left − right", "Paired 95%"]
        rows = []
        for k in DISPLAY if brief else TARGET:
            row = line(k, values[k])
            if brief and values[k]["estimate"] != 0:
                i = 2 if values[k]["estimate"] > 0 else 3
                row[i] = f"**{row[i]}**"
            rows.append(row)
        yield table(columns, rows)


def compact(d):
    """Summarize differences without claiming an effect on classification."""
    return "\n\n".join([
        "**Which properties are easier to read out?** We fit the same [scikit-learn ridge regression]"
        "(https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) to each "
        "representation on the retained validation rows, with penalty one. Higher test R² is "
        "better. Bold marks the better point estimate. Each interval below resamples the same "
        "test jets for both models. It omits refitting and training variation. "
        "[All properties and matched comparisons](reports/reviews/paired-readouts.md)",
        *(t for task, panel in panels(d) for t in comparisons(task, panel, True)),
    ])


def full(d):
    """Keep a single navigable record of every paired result, including unfavorable effects."""
    data = d["paired_readouts"]
    parts = [
        "# Can the same regression recover more from one representation?",
        "[Additional diagnostic plan](paired-diagnostics-plan.md) · [All controls](probe-sensitivity.md) · "
        "[Top differences](../../results/probes/paired.json) · [Paired implementation](../../src/collider_ml/evaluation/paired_probes.py) "
        "· [SciPy verification](../../scripts/verify_paired_readouts.py)",
        "We compare frozen representations at fixed ridge penalty one on the same retained rows. "
        "A higher R² means lower squared prediction error for **the same target on the same jets**. "
        "The models can have different representation widths. This test concerns linearly accessible "
        "information. It cannot establish that the classification decision uses a particular property.",
        "The [axis definitions, radius and masks](probe-check-plan.md) and [observable arrays](../../results/probes/observables.json) "
        "are shared across taggers within each task. The local and FastJet definitions produce different "
        "targets. We keep the original input-based mask for these earlier readouts. "
        "[Shared signal momenta](top-source-overlap.md) can remain on Top.",
        r"For fixed predictions $a_i,b_i$ and targets $y_i$, the [R² difference](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html) is",
        r"$$R^2_a-R^2_b = \frac{\sum_i((y_i-b_i)^2-(y_i-a_i)^2)}{\sum_i (y_i-\bar y)^2}.$$",
        f"Each of {data['draws']:,} [paired resamples](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) "
        f"uses ordinary row sampling with replacement (seed {data['seed']}). Compute the test mean and both "
        "scores again in that draw. The pointwise ranges use percentiles 2.5 and 97.5 of the **differences**. "
        "They assume independent test jets and condition on the trained networks and fitted readouts. "
        "An interval including zero leaves the direction uncertain. We make no joint coverage claim or "
        "multiple-testing decision. The original outcomes were known for all archived models when this check was added.",
    ]
    for task, panel in panels(d):
        parts += comparisons(task, panel, False)
        if task == "QG":
            parts += [
                "### Additional controls for the slim model",
                "The additional readouts use the same seeds as the [M4a controls](probe-sensitivity.md). "
                "Fixed uses retained validation targets. Shuffled permutes them before fitting. Mean predicts "
                "their validation mean. [Raw arrays](../../results/qg_followup/diagnostics.npz) · "
                "[Checks and intervals](../../results/qg_followup/comparison.json)",
                table(["Target", "Validation", "Test", "Fixed", "Shuffled", "Mean"], (
                    [TARGET[k], str(r["n_val"]), str(r["n_test"]),
                     *(f"{r[m]['estimate']:.6f}" for m in ("fixed", "permuted", "constant"))]
                    for k, r in panel["slim"].items()
                )),
            ]
    return "\n\n".join(parts)

def manuscript(d):
    """Report every target for the main Top and QG references on their own populations."""
    from .manuscript import tabular

    lines = [
        r"\clearpage\subsection{Paired linear readout differences}",
        r"\begingroup\small\setlength{\parskip}{3pt}"
        r"We use the same test jets and the same observable for each paired comparison. "
        r"The two regression fits have separate validation scalers and coefficients, each with unit penalty. "
        r"With $a,b$ the first and second readout and $y$ the test target,",
        r"\[\Delta R^2=\frac{\sum_i((y_i-b_i)^2-(y_i-a_i)^2)}{\sum_i(y_i-\bar y)^2}.\]",
        rf"Across {d['paired_readouts']['draws']:,} ordinary row resamples we recompute both scores and "
        r"the test mean in the same draw. Positive favors the first readout. Pointwise percentile intervals "
        r"assume independent jets, conditioning on these fits. The "
        r"\repo{reports/reviews/paired-diagnostics-plan.md}{supplement} was specified after seeing the "
        r"original marginals and before the additional QG test predictions.",
    ]
    for task, panel in panels(d):
        key = "M2v3-B2" if task == "Top" else "M4a-slim"
        a, b = key.split("-")
        rows = []
        for k, r in panel["pairs"][key].items():
            text = TARGET[k].replace("τ", r"\tau").replace("₁", "_1").replace("₂", "_2").replace("₃", "_3")
            if k not in BASIC:
                method, token = text.split()
                text = method+" $"+token+"$"
            rows.append([
                text, f"{r['n']:,}", f"{r['left']:.5f}", f"{r['right']:.5f}",
                f"${r['estimate']:+.5f}$", f"$[{r['ci95_low']:+.5f}, {r['ci95_high']:+.5f}]$",
            ])
        name = "paired_probes_"+task.lower()
        tabular(name, "lrrrrr", ["Target", "Jets", a, b, r"$\Delta R^2$", r"Paired 95\% interval"], rows)
        lines.append(
            rf"\results{{{name}}}{{{task} test $R^2$ on retained jets. A stronger readout need not "
            r"translate to better classification.}{\footnotesize}"
        )
    lines.append(
        r"The \repo{reports/reviews/paired-readouts.md}{other model pairs and controls} use the same "
        r"definitions. Each interval concerns one property. It does not account for training variation "
        r"or simultaneous comparisons.\par\endgroup"
    )
    return "\n".join(lines)
