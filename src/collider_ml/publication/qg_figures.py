"""Show generator-resolved distributions, actual checkpoints and transferred cuts."""

from .figures import BLUE, LINE, ORANGE, SLATE, TEAL, VIOLET, plt, save, title
from .qg import DOMAINS

LABELS = {"m4a": "M4a (ours)", "slim": "Slim (prior)"}


def counts(q):
    """Single-count probabilities sum to one per class, with common scales across panels."""
    fig, panels = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(12.8, 5))
    title(
        fig, "Constituent counts for light-quark and gluon jets",
        "Fraction of each class at each raw count  ·  curves join adjacent integers  ·  the simple baseline uses counts capped at 128",
    )
    fig.subplots_adjust(left=.077, right=.985, bottom=.155, top=.7, wspace=.105)
    for ax, generator in zip(panels, ("pythia", "herwig"), strict=True):
        row = q["sources"][generator]
        ax.set_title(
            f"{DOMAINS[generator]}    /    negative count AUC {row['count_auc']:.4f}",
            loc="left", fontsize=12, weight="bold", pad=10,
        )
        for name, color, line in (("quark", TEAL, "-"), ("gluon", VIOLET, "--")):
            s = row["multiplicity"][name]
            values = [100*v/s["n"] for v in s["histogram"]]
            ax.plot(values, line, lw=2, color=color, label=f"{name.capitalize()}   mean {s['mean']:.1f}")
        ax.axvline(128, ymax=.72, ls=":", lw=1.1, color=SLATE)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=LINE, zorder=-2)
        ax.set_xlabel("Constituents per jet")
        ax.legend(loc="upper right", frameon=False, fontsize=10)
    panels[0].set_ylabel("Jets in class (%)")
    save(fig, "qg_counts")


def training(d):
    """Same horizontal axis and no smoothing or projection for the paused fit."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
    slim = d["qg"]["fit"]
    title(
        fig, "A new same-width fit on Pythia",
        f"Logged training steps  ·  first {slim['prefix']:,} validation jets  ·  rings mark the selected checkpoints  ·  vertical ranges differ",
    )
    fig.subplots_adjust(left=.059, right=.985, bottom=.19, top=.734, wspace=.26)
    rows = [
        (LABELS["m4a"], d["logs"]["M4a"], TEAL, "-"),
        ("B5a (prior, paused)", d["logs"]["B5a"], ORANGE, ":"),
        (LABELS["slim"], {**slim, "training": slim["train"]}, BLUE, "--"),
    ]
    for name, record, color, line in rows:
        training = record["training"]
        axes[0].plot(
            [x[0]/1000 for x in training], [x[1] for x in training], line,
            color=color, lw=1.1, alpha=.9, label=name,
        )
        for k, ax in zip(("val_loss", "val_roc_auc"), axes[1:], strict=True):
            values = record["validation"]
            ax.plot(
                [r["step"]/1000 for r in values], [r[k] for r in values],
                line, color=color, lw=1.9, marker=".", label=name,
            )
            if "paused" not in name:
                chosen = next(r for r in values if r["step"] == record["best_step"])
                ax.plot(chosen["step"]/1000, chosen[k], "o", ms=11, mec=color, mew=1.6, mfc="none")
    for ax, heading in zip(axes, ("Training loss ↓", "Validation loss ↓", "Validation AUC ↑"), strict=True):
        ax.set_title(heading, loc="left", fontsize=12, weight="bold")
        ax.grid(axis="y", color=LINE)
        ax.set_xlim(-2, slim["total_steps"]/1000+3)
        ax.set_xlabel("Updates (thousands)")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    save(fig, "qg_fit")


def transport(q):
    """Separate marginal jet uncertainty and the conditional efficiencies at fixed cuts."""
    t = q["transfer"]
    keys = list(q["receipts"])
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.85))
    title(
        fig, "What changes when only the evaluation simulation changes?",
        "Pointwise 95% intervals  ·  stratified bootstrap for loss  ·  Wilson for passing rates at unchanged Pythia validation thresholds",
    )
    fig.subplots_adjust(left=.11, right=.98, bottom=.225, top=.711, wspace=.67)
    names = [LABELS[k] for k in keys]
    cuts = [(k, rate) for k in keys for rate in ("50", "30")]
    for domain, color, symbol, offset in (("pythia", TEAL, "o", -.11), ("herwig", VIOLET, "s", .11)):
        for ax, label in zip(axes, ("loss", "quark", "gluon"), strict=True):
            lines = []
            if label == "loss":
                for k in keys:
                    r = t[domain][k]["intervals"]["nll"]
                    lines.append((r["estimate"], r["ci95_low"], r["ci95_high"]))
            else:
                for k, rate in cuts:
                    r = t["cuts"][k][rate][domain][label]
                    lines.append((100*r["estimate"], *(100*x for x in r["ci95"])))
            for i, (x, lo, hi) in enumerate(lines):
                y = i+offset
                ax.plot([lo, hi], [y, y], color=color, lw=2.2)
                ax.plot(x, y, symbol, color=color, ms=5, label=DOMAINS[domain] if i == 0 else None)
                ax.plot([lo, hi], [y, y], "|", color=color, ms=7)
    for ax, label in zip(axes, ("Raw loss (nats)", "Quarks passing (%)", "Gluons passing (%)"), strict=True):
        values = names if ax is axes[0] else [f"{LABELS[k]}  {r}%" for k, r in cuts]
        ax.set_yticks(range(len(values)), values)
        ax.set_ylim(len(values)-.48, -.48)
        ax.set_title(label, fontsize=12, fontweight="bold", loc="left", pad=10)
        ax.grid(axis="x", color=LINE)
        ax.set_axisbelow(True)
        ax.set_xlim(left=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.text(.5, .127, "Percentages beside model names indicate the requested validation quark efficiencies.", ha="center", color=SLATE)
    save(fig, "qg_transfer")


def render(d):
    q = d["qg"]
    counts(q)
    if "fit" in q:
        training(d)
    if q["transfer"]:
        transport(q)
