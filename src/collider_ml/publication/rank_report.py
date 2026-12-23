"""Report pooled rank statistics separately from the earlier within-bin comparison."""

import csv
import math

from collider_ml.evaluation.controls import CELLS, STEPS
from collider_ml.evaluation.rank_records import evaluate

from .data import RESULTS, ROOT, read, update
from .tables import table


def crosscheck(report, values):
    """Match all independent R rows by identity and validate the printed moments."""
    expected = {(model, part) for model in report["states"] for part in report["groups"]}
    version = {}
    maximum = 0.
    for ref in values:
        key = model, part = ref["model"], ref["scheme"]
        if key not in expected:
            raise ValueError(f"Unknown or duplicate result {key}")
        expected.remove(key)
        row = report["states"][model]
        observed = row["observed"], row[part]["mean"], row[part]["sd"]
        errors = [abs(float(ref[k])-x) for k, x in zip(("observed", "mean", "sd"), observed, strict=True)]
        # write.table rounds the three displayed values. The reported difference
        # uses the original R doubles before export (scripts/verify_control_ranks.R).
        error = float(ref["max_abs_error"])
        if not (0 <= error < 1e-12 and all(math.isfinite(x) and x < 1e-12 for x in errors)
                and abs(max(errors)-error) < 2e-15):
            raise ValueError(f"Discrepancy with R for {key}")
        maximum = max(error, maximum)
        for k in ("R", "coin", "libcoin", "pROC"):
            if not ref[k] or version.setdefault(k, ref[k]) != ref[k]:
                raise ValueError("Missing or inconsistent software versions")
    if expected:
        raise ValueError(f"Missing comparisons {expected}")
    return {"checks": len(values), "maximum": maximum, "versions": version}


def verified(records):
    """Reject stale tables or missing reference rows during publication."""
    report, _ = evaluate(records)
    saved = read("controls/ranks")
    from collider_ml.evaluation.control_records import check_numbers

    check_numbers(report["states"], saved["states"])
    check_numbers(saved["states"], report["states"])
    if {**report, "states": saved["states"]} != saved:
        raise ValueError("Unexpected panel or group")
    with (RESULTS / "controls/rank_crosscheck.tsv").open() as stream:
        return {**saved, "crosscheck": crosscheck(report, list(csv.DictReader(stream, delimiter="\t")))}


def final_rows(r):
    """Keep the original cell order at the endpoint specified before analysis."""
    return [r["states"][f"cell{i}_{STEPS[-1]}"] for i in range(1, len(CELLS)+1)]


def summary(r):
    """Include failures and ties, even when the average over cells would hide them."""
    rows = final_rows(r)
    diffs = [x["joint"]["residual"] for x in rows]
    misses = [str(i) for i, x in enumerate(rows, 1)
              if abs(x["joint"]["residual"]) >= abs(x["observed"]-.5)]
    extra = f" Ties or misses in cells {', '.join(misses)}." if misses else ""
    old = r["states"]["C1a"]
    return (
        f"On validation panel B, for {len(rows)-len(misses)} of {len(rows)} final shuffled-training-label "
        "controls, reassigning evaluation labels within mass and particle-count bins gave an average "
        f"AUC closer to the observed AUC than the unrestricted mean of 0.5.{extra} Observed minus "
        f"expected AUC ranged from {min(diffs):+.6f} to {max(diffs):+.6f}. "
        f"Our original label control C1a still scored {old['observed']:.6f} against a joint-bin "
        f"mean of {old['joint']['mean']:.6f} on B. The remaining gap has no unique explanation. "
        "This post hoc check cannot rule out leakage."
    )


def measures(r):
    """Expose the complete panel, all four partitions and every diagnostic state."""
    stats = r["crosscheck"]
    versions = ", ".join(f"{k} {v}" for k, v in stats["versions"].items())
    n0, n1 = r["class_counts"]
    columns = {"global": "Unrestricted", "mass": "Mass", "count": "Count", "joint": "Joint"}
    groups = table(
        ["Labels shuffled within", "Bins", "One class", "Rows in mixed bins", "Fixed rows"],
        [(columns[k], x["bins"], x["pure"], f"{x['exchangeable_rows']:,}", f"{n0+n1-x['exchangeable_rows']:,}")
         for k, x in r["groups"].items()],
    )
    scores = []
    for key, row in r["states"].items():
        if key.startswith("cell"):
            cell, step = key[4:].split("_")
            seed, perm = CELLS[int(cell)-1]
            name = f"Cell {cell} · {seed}/{perm} · {int(step):,}"
        else:
            name = f"{key} · archived"
        means = [f"{row[k]['mean']:.6f} ± {row[k]['sd']:.6f}" for k in columns]
        scores.append([name, f"{row['observed']:.6f}", *means, f"{row['joint']['residual']:+.6f}"])
    return "\n\n".join([
        summary(r),
        f"Same {n0+n1:,} jets throughout, with {n1:,} signal and {n0:,} background jets. "
        "Only jets in mixed bins can change class. The joint partition also coarsens count.",
        groups,
        "![Observed pooled AUC, joint-bin mean and signed differences for the final controls "
        "and two context rows](../../assets/figures/rank_reference.png)",
        "The first column gives training seed / permutation seed and optimizer step. The four reference "
        "columns give the mean ± one randomization SD. The last column subtracts the joint mean from "
        "the observed value. Training seed fixes the initialization and order, so repeated starts "
        "in the table supply no independent replications.",
        table(["State", "Observed", *columns.values(), "Difference"], scores),
        f"[Independent R calculation](../../results/controls/rank_crosscheck.tsv) with {versions}. "
        f"Across {stats['checks']} state and partition combinations the largest absolute discrepancy "
        f"in AUC, mean or SD before display rounding was {stats['maximum']:.3g}.",
    ])


def render(r):
    """Keep the report and the figure tied to the same numerical checks."""
    update(ROOT/"reports/reviews/control-ranking.md", {"measurements": measures(r)})
    figure(r)



def figure(r):
    """Distinguish a randomization reference from an interval on observed performance."""
    from .figures import BLUE, LINE, ORANGE, SLATE, TEAL, plt, save, title

    rows = final_rows(r)
    labels = [f"Our control {i}" for i in range(1, len(rows)+1)]
    for key in ("C1a", "M2v3"):
        rows.append(r["states"][key])
        labels.append("Our control C1a" if key == "C1a" else "Our M2v3")
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(12.4, 6.3),
                                     gridspec_kw={"width_ratios": [1.36, 1]})
    title(fig, "Which rankings survive a shuffle within similar jets?",
          "Top validation B   /   fixed final controls above the line   /   historical comparisons below it")
    ys = range(len(rows))
    for ax, null in ((left, .5), (right, 0)):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=LINE)
        ax.axvline(null, lw=1.2, ls="--", color=SLATE)
        ax.axhline(len(CELLS)-.5, color=SLATE, ls=":")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    for i, row in enumerate(rows):
        x = row["joint"]
        left.plot([row["observed"], x["mean"]], [i, i], lw=2, color=SLATE)
        left.scatter(row["observed"], i+.12, s=35, color=BLUE, zorder=5, label="Observed" if not i else None)
        left.errorbar(x["mean"], i-.12, xerr=x["sd"], fmt="D", color=ORANGE, ms=5, capsize=3,
                      label="Joint mean ± 1 permutation SD" if not i else None)
        right.hlines(i, 0, x["residual"], color=TEAL)
        right.scatter(x["residual"], i, color=TEAL, s=28)
        right.text(.994, i, f"{x['residual']:+.5f}", ha="right", va="center",
                   transform=right.get_yaxis_transform(), color=SLATE)
    left.set(yticks=list(ys), yticklabels=labels, xlim=(0, 1.01), ylim=(len(rows)-.4, -.6),
             xlabel="Pooled ROC AUC")
    right.set(xlim=(-.035, .098), xticks=[-.02, 0, .02, .04, .06], xlabel="Observed − joint mean")
    left.legend(ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(-.01, 1))
    right.set_title("Signed difference", loc="left", fontsize=11, pad=11, weight="bold")
    fig.text(.04, .036, "Shuffle evaluation labels within 10 GeV × 5-particle bins. Tiny SDs can be hidden "
             "by symbols. The bars describe label assignments at fixed scores.", color=SLATE, fontsize=10)
    fig.subplots_adjust(left=.16, right=.97, top=.74, bottom=.16, wspace=.1)
    save(fig, "rank_reference")


def appendix(r):
    """Document the estimand and exact finite-population moments used in the figure."""
    return "\n\n".join([
        r"\clearpage\section{Restricted permutations on the validation panel}",
        r"We asked whether preserving the association of class with mass and multiplicity moves the "
        r"permutation mean closer to the observed AUC. This post hoc diagnostic uses fixed scores "
        r"and full-panel ranks. The earlier conditional comparison ranks only within eligible bins. "
        r"We retain even pure bins. Each contributes its fixed positive ranks and zero variance.",
        r"Write $r_i$ for the ascending global midrank, $n_1,n_0$ for the two class counts, "
        r"$D=n_1n_0$, $b=n_1(n_1+1)/2$. The pooled AUC is $(\sum_i y_i r_i-b)/D$. "
        r"Within bin $g$ choose $k_g$ positives uniformly from $n_g$ jets without replacement, "
        r"independently across bins. For bin mean rank $\bar r_g$, the "
        r"\href{https://www.jstatsoft.org/article/view/v028i08}{linear permutation statistic} gives",
        r"\[\mathbb E_\pi A=\frac{\sum_g k_g\bar r_g-b}{D},\qquad "
        r"\mathrm{Var}_\pi A=\frac{1}{D^2}\sum_{g:n_g>1}\frac{k_g(n_g-k_g)}{n_g(n_g-1)}"
        r"\sum_{i\in g}(r_i-\bar r_g)^2.\]",
        summary(r),
        r"\plot{rank_reference}{Observed and expected AUC on B. The SD quantifies variation over "
        r"label assignments, distinct from sampling uncertainty. Historical M2v3 selection used a "
        r"prefix overlapping this panel.}{rankreference}",
        r"See the \repo{reports/reviews/control-ranking.md}{complete results and derivation}, "
        r"\repo{results/controls/rank_crosscheck.tsv}{independent R checks} and "
        r"\href{https://arxiv.org/abs/1911.05139}{interpretation limits}.",
    ])
