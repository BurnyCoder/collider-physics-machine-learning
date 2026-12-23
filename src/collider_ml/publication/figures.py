"""Plot measured estimates, uncertainty and event-level predictions from the publication data."""

import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import MaxNLocator

from .data import ROOT
from .tables import interval

INK, SLATE, LINE = "#102741", "#435875", "#dce6ee"
BLUE, TEAL, ORANGE, VIOLET = "#1557a8", "#00776b", "#bb4b12", "#7442a4"
PALETTE = {"M2v3": TEAL, "M2v2": VIOLET, "B1": ORANGE, "B2": BLUE, "M4a": TEAL, "B5a": BLUE}


def credited(key):
    """Use compact labels on plots, including in the shared examples and legends."""
    from .attribution import ROLES

    role = ROLES[key]
    if "control" in role:
        return "Our control " + key
    return key + (" (prior)" if role.startswith("prior") else " (ours)")


def save(fig, name):
    """The paper and README must show exactly the same plot."""
    path = ROOT / "assets" / "figures" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, metadata={"Software": "Matplotlib"})
    plt.close(fig)
    dest = ROOT / "paper" / "figures" / path.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, dest)


def title(fig, heading, note):
    """Reserve a stable top margin instead of overlaying the data or error bars."""
    fig.text(0.04, 0.94, heading, fontsize=18, weight="bold", va="top")
    fig.text(0.04, 0.94 - 0.36 / fig.get_figheight(), note, color=SLATE, fontsize=11, va="top")


def rejection(data, dataset):
    """Local percentiles and quoted literature spreads have deliberately different symbols."""
    top = dataset == "top"
    rows = [
        (credited(k) + "  ·  " + r["label"].replace("M2v2", "earlier model"), r, True)
        for k, r in data["runs"].items()
        if r["dataset"] == dataset
    ]
    if not top and "comparison" in data["qg"]:
        intervals = data["qg"]["comparison"]["slim_intervals"]
        rows.append(("L-GATr-slim (prior)  ·  same width", {"full_intervals": intervals}, True))
    count = len(rows)
    rows += [
        ("Published  ·  " + r["name"] + ("  (pretrained)" if r["training"] == "pretrained" else ""), r, False)
        for r in data["references"]
        if r["dataset"] == dataset
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 0.32 * len(rows) + 2.66), sharey=True)
    title(
        fig,
        "Top tagging" if top else "Quark–gluon tagging  /  separate training",
        "Background rejection at fixed signal efficiency  ·  higher is better  ·  paper values give context across different recipes",
    )
    fig.subplots_adjust(
        left=0.342,
        right=0.977,
        wspace=0.12,
        top=1 - 1.45 / fig.get_figheight(),
        bottom=0.91 / fig.get_figheight(),
    )
    for ax, metric in zip(axes, ["r50", "r30"], strict=True):
        ax.set_title(
            f"{metric.upper()}   /   {metric[1:]}% signal efficiency", fontsize=11, loc="left"
        )
        ax.set_ylim(len(rows) - 0.45, -0.55)
        ax.axhspan(-0.55, count - 0.5, color="#eaf7f4", zorder=-2)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9.6)
        ax.tick_params(axis="both", length=0, pad=6)
        ax.grid(axis="x", color=LINE)
        ax.set_axisbelow(True)
        largest = 0
        for i, (_, r, local) in enumerate(rows):
            if local:
                ci = r["full_intervals"][metric]
                x, lo, hi = ci["estimate"], ci["ci95_low"], ci["ci95_high"]
            else:
                x, error = r[metric], r[metric + "_err"]
                lo, hi = x - error, x + error
            c = TEAL if local else SLATE
            ax.errorbar(
                x,
                i,
                xerr=[[x - lo], [hi - x]],
                fmt="o" if local else "s",
                color=c,
                mfc=c if local else "white",
                markersize=6.2 if local else 5,
                capsize=3,
                linewidth=1.6,
                clip_on=False,
            )
            ax.annotate(
                f"{x:g}" if not local else f"{x:.1f}",
                (hi, i),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                color=c,
                fontsize=9,
                weight="bold" if local else "normal",
            )
            largest = max(largest, hi)
        ax.set_xlim(0, largest * 1.19)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    fig.legend(
        handles=[
            Line2D(
                [], [], marker="o", color=TEAL, label="Local  ·  one seed, 95% jet bootstrap CI"
            ),
            Line2D(
                [],
                [],
                marker="s",
                mfc="white",
                color=SLATE,
                label="Published  ·  ± as reported by each source",
            ),
        ],
        loc="lower center",
        ncols=2,
        bbox_to_anchor=(0.5, 0.035),
        frameon=False,
        fontsize=10,
    )
    save(fig, "leaderboard_comparison" if top else "qg_exp_comparison")


def contrasts(data):
    """Show zero and both signs. Separate axes avoid mixing unlike units."""
    fig, axs = plt.subplots(2, 2, figsize=(12.8, 6.8))
    title(
        fig,
        "What changes over the wider baseline?",
        f"M2v3 (ours) minus B2 (prior, widened)  ·  95% intervals from {data['runs']['M2v3']['replicates']:,} paired draws  ·  dashed line marks zero",
    )
    fig.subplots_adjust(left=0.10, right=0.96, top=0.775, bottom=0.105, wspace=0.30, hspace=0.64)
    for ax, (metric, caption) in zip(
        axs.ravel(),
        [
            ("nll", "Raw log loss   /   lower is better"),
            ("roc_auc", "ROC AUC   /   higher is better"),
            ("r50", "R50   /   higher is better"),
            ("r30", "R30   /   higher is better"),
        ],
        strict=True,
    ):
        ax.set_title(caption, loc="left", fontsize=12, weight="bold")
        ax.axvline(0, ls="--", color=SLATE, lw=1.2)
        for i, (panel, color) in enumerate([("full", BLUE), ("filtered", TEAL)]):
            ci = data["pairs"]["B2"][panel][metric]
            x = ci["estimate"]
            ax.errorbar(
                x,
                i,
                xerr=[[x - ci["ci95_low"]], [ci["ci95_high"] - x]],
                fmt="o",
                color=color,
                capsize=5,
                lw=2.2,
            )
            ax.text(
                0.02,
                0.835 - i * 0.49,
                interval(ci, metric, signed=True),
                color=color,
                transform=ax.transAxes,
                fontsize=10,
            )
        ax.set_ylim(1.47, -0.59)
        ax.set_yticks([0, 1], ["Full", "Filtered"])
        ax.margins(x=0.085)
        ax.grid(axis="x", color=LINE, zorder=-2)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.ticklabel_format(axis="x", style="plain")
    save(fig, "paired_intervals")


def curves(data):
    """Recover log order, including restart points. Do not extrapolate B5a to the endpoint."""
    from .trajectories import segments

    fig, axs = plt.subplots(1, 2, figsize=(13.6, 5.2))
    n = data["runs"]["M2v3"]["prefix"]
    title(
        fig,
        "Validation during training",
        f"First {n:,} jets per task  ·  unsmoothed  ·  × earlier attempt  ·  open ring at M2v3 (ours) restart",
    )
    fig.subplots_adjust(left=0.07, right=0.974, top=0.745, bottom=0.14, wspace=0.24)
    for ax, keys, metric, name in [
        (axs[0], ["M2v3", "B2", "B1", "M2v2"], "val_loss", "Top  /  cross-entropy ↓"),
        (axs[1], ["M4a", "B5a"] + (["slim"] if "fit" in data["qg"] else []), "val_roc_auc", "QG  /  ROC AUC ↑"),
    ]:
        ax.set_title(name, loc="left", weight="bold", fontsize=12)
        for k, line in zip(keys, ("-", "--", "-.", ":"), strict=False):
            current = k == "slim"
            record = data["qg"]["fit"] if current else data["logs"][k]
            label = "Slim (prior, fresh)" if current else credited(k) + (" paused" if k == "B5a" else "")
            color = ORANGE if current else PALETTE[k]
            # Separate paths preserve both observations at a repeated step.
            parts = list(segments(record["validation"]))
            for i, events in enumerate(parts):
                x = [e["step"]/1000 for e in events]
                y = [e[metric] for e in events]
                ax.plot(x, y, line, lw=1.9, marker="o", ms=3.5, color=color, label=label if not i else None)
                if i < len(parts)-1:
                    ax.plot(x[-1], y[-1], "x", color=color, ms=9, mew=2, zorder=5)
                if k == "M2v3":
                    restart, = record["resumed_at"]
                    j = x.index(restart/1000)
                    ax.plot(x[j], y[j], "o", ms=10, mfc="none", color=color, mew=1.6, zorder=6)
        ax.set_xlabel("Optimizer steps (thousands)")
        ax.grid(color=LINE, lw=0.7)
        ax.legend(
            ncols=2,
            fontsize=10,
            frameon=False,
            loc="upper right" if metric == "val_loss" else "lower right",
        )
    save(fig, "training_curves")


def jet(ax, sample, limit, area=1.6):
    """Constituent marker area is proportional to pT. Use common limits within a figure."""
    p = sample["constituents"]
    ax.scatter(
        [v["deta"] for v in p],
        [v["dphi"] for v in p],
        s=[area * v["pt"] for v in p],
        c=BLUE if sample["true_label"] else ORANGE,
        alpha=0.78,
        linewidths=0.35,
        edgecolors=INK,
    )
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
    ax.axhline(0, lw=0.6, color=LINE, zorder=-1)
    ax.axvline(0, lw=0.6, color=LINE, zorder=-1)
    ax.set_facecolor("#f4f8fb")
    ax.tick_params(labelsize=8, length=0)


def examples(data):
    """Keep the original illustration cohort, including all eight available examples."""
    samples = data["runs"]["M2v3"]["samples"]
    limit = max(
        0.9,
        0.10
        + max(
            abs(v[axis]) for s in samples for v in s["constituents"] for axis in ("deta", "dphi")
        ),
    )
    fig, axs = plt.subplots(2, 4, figsize=(13.5, 9.1))
    title(
        fig,
        "From a jet to a prediction",
        f"Top test  ·  up to {max(len(s['constituents']) for s in samples)} constituents  ·  blue for top, orange for QCD  ·  marker area proportional to transverse momentum",
    )
    fig.text(.04, .834, "Our model M2v3 and our label control C1a   /   prior models B2 (widened) and C2 (adapted)   /   raw probability of top",
             fontsize=11, color=SLATE)
    fig.subplots_adjust(left=0.049, right=0.978, bottom=0.12, top=0.758, hspace=0.65, wspace=0.18)
    for i, (ax, sample) in enumerate(zip(axs.ravel(), samples, strict=True)):
        jet(ax, sample, limit)
        ax.set_title(
            f"#{sample['index']}   {sample['true_name']}  ·  {sample['jet_mass']:.1f} GeV\n"
            + f"pT {sample['jet_pt']:.0f} GeV   /   {sample['multiplicity']} particles",
            color=INK,
            fontsize=10,
            loc="left",
            pad=6,
        )
        ax.set_xticks([-0.5, 0, 0.5])
        ax.set_yticks([-0.5, 0, 0.5])
        if i % 4 == 0:
            ax.set_ylabel("Δφ (rad)")
        for j, keys in enumerate([("M2v3", "B2"), ("C2", "C1a")]):
            labels = [
                f"{key}  {data['runs'][key]['samples'][i]['probabilities'][1]:.4f}" for key in keys
            ]
            ax.text(
                0,
                -0.16 - j * 0.088,
                "    ".join(labels),
                transform=ax.transAxes,
                size=9,
                color=TEAL if j == 0 else SLATE,
            )
    fig.text(
        0.045,
        0.022,
        "Horizontal axis Δ η    /    Values below each jet are rounded raw top probabilities. The truth-balanced examples do not estimate accuracy.",
        color=SLATE,
        fontsize=10,
    )
    save(fig, "sample_jets_comparison")


def canvas(size, dark=False):
    """Use figure-relative coordinates for annotated method diagrams."""
    fig = plt.figure(figsize=size, facecolor=INK if dark else "white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, heading, body, color, size=11):
    """Keep mathematical text selectable in the accompanying manuscript."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.005,rounding_size=0.012",
            linewidth=1.2,
            facecolor="white",
            edgecolor=color,
        )
    )
    ax.text(x + 0.013, y + h - 0.022, heading, weight="bold", color=color, size=size + 1, va="top")
    ax.text(x + 0.013, y + h - 0.062, body, color=INK, size=size, va="top", linespacing=1.45)


def arrow(ax, x, y, dest_x, dest_y):
    ax.annotate(
        "",
        (dest_x, dest_y),
        (x, y),
        arrowprops={"arrowstyle": "-|>", "color": SLATE, "lw": 1.6, "mutation_scale": 15},
    )


def architecture(data):
    """Separate the tested detector inputs and joint boosts from the proposed hybrid."""
    fig, ax = canvas((14.6, 8.3))
    r = data["runs"]["M2v3"]
    cfg = r["config"]
    model = cfg["model"]
    ax.text(0.035, 0.94, "M2v3 (ours)  /  extending Petitjean et al.’s L-GATr-slim", size=22, weight="bold")
    ax.text(
        0.035,
        0.89,
        "Arrows show data flow. Reference vectors must transform with the particles for the symmetry argument.",
        color=SLATE,
        size=12,
    )
    box(
        ax,
        0.035,
        0.65,
        0.23,
        0.18,
        "01   Reconstructed jet",
        f"Up to {cfg['data']['max_constituents']} particles\n(E, pₓ, pᵧ, pz) in GeV\nMask excludes padding",
        BLUE,
    )
    box(
        ax,
        0.318,
        0.65,
        0.30,
        0.18,
        "02   Prior token embedding",
        f"Momenta / {model['units']:g} GeV + type flags\nTwo beams, time and a global token\n{model['hidden_v_channels']} vectors + {model['hidden_s_channels']} scalars per token",
        BLUE,
    )
    box(
        ax,
        0.669,
        0.65,
        0.293,
        0.18,
        f"03   Self-attention   × {model['num_blocks']}",
        f"Prior SlimRMSNorm  ·  {model['num_heads']} heads\nMinkowski and scalar products\nAdd our shared pair bias per head",
        TEAL,
    )
    box(
        ax,
        0.035,
        0.38,
        0.583,
        0.18,
        "Our pair network   /   particle pairs in the jet rest frame",
        "Use unscaled momenta and a double-precision boost\nLog features with offsets  ·  pair mass², chord, kT, energy sharing, energy fraction\nShared MLP with zero output weights at initialization  →  layer and head gates",
        VIOLET,
        size=10.4,
    )
    box(
        ax,
        0.669,
        0.38,
        0.293,
        0.18,
        "04   Our coupled gates",
        "Scalars enter the vector gate\nVector products feed scalar channels\nResidual updates within each block",
        TEAL,
    )
    box(
        ax,
        0.669,
        0.115,
        0.293,
        0.18,
        "05   Prior global readout",
        "Final scalar features → two logits\nTrain with cross-entropy\nOur split Muon + standard AdamW",
        BLUE,
    )
    box(
        ax,
        0.318,
        0.115,
        0.30,
        0.18,
        "06   Evaluation",
        "Select checkpoint by validation AUC\nFit temperature on validation logits\nTest on full and filtered jets",
        BLUE,
    )
    box(
        ax,
        0.035,
        0.115,
        0.23,
        0.18,
        "Track 2   /   deferred",
        "Prior model · OmniLearned\nWe propose flips and fusion\nNo measured result",
        SLATE,
    )
    for path in [
        (0.271, 0.74, 0.311, 0.74),
        (0.624, 0.74, 0.662, 0.74),
        (0.145, 0.644, 0.145, 0.568),
        (0.623, 0.51, 0.663, 0.661),
        (0.81, 0.644, 0.81, 0.566),
        (0.81, 0.374, 0.81, 0.301),
        (0.663, 0.2, 0.624, 0.2),
    ]:
        arrow(ax, *path)
    ax.text(
        0.035,
        0.045,
        "QG uses a separate fit with particle identities. The Top model comparison changes the pair bias and both coupling paths together.",
        size=11,
        color=SLATE,
    )
    save(fig, "architecture_diagram")


def summary(data):
    """Compact social card with an event, a controlled contrast and the failure case."""
    fig, ax = canvas((13.5, 7.6), dark=True)
    accent = "#79ead3"
    runs, diff = data["runs"], data["pairs"]["B2"]["full"]
    r = runs["M2v3"]
    sample = r["samples"][1]
    ax.text(
        0.052,
        0.90,
        "COLLIDER PHYSICS    /    SIMULATED TOP TAGGING",
        color=accent,
        size=13,
        weight="bold",
    )
    ax.text(
        0.052,
        0.792,
        "Can particle pairs help identify a top jet?",
        size=27,
        weight="bold",
        color="white",
    )
    ax.text(
        0.052,
        0.722,
        "Our rest-frame pair bias and coupled gates extend Petitjean et al.’s L-GATr-slim.",
        size=13,
        color="#e1ecff",
    )
    event = fig.add_axes((0.045, 0.269, 0.25, 0.405))
    jet(event, sample, 1.0, 2.6)
    event.set_xticks([])
    event.set_yticks([])
    ax.text(
        0.058,
        0.222,
        f"Top jet #{sample['index']}   /   {sample['jet_mass']:.1f} GeV",
        color="white",
        size=13,
        weight="bold",
    )
    ax.text(0.058, 0.175, "Marker area scales with pT", color="#bfd3eb", size=11)
    ax.text(0.335, 0.615, "Metric", color="white", size=12, weight="bold")
    ax.text(0.433, 0.615, "M2v3 (ours)", color=accent, size=11.4, weight="bold")
    ax.text(0.537, 0.615, "B2 (prior)", color="white", size=11.4, weight="bold")
    ax.text(0.638, 0.615, f"Ours − prior  [95% CI, {r['replicates']:,} draws]", color="#bfd3eb", size=11.1)
    for i, (metric, label) in enumerate(
        [
            ("nll", "Log loss  ↓"),
            ("roc_auc", "AUC  ↑"),
            ("r50", "R50  ↑"),
            ("r30", "R30  ↑"),
        ]
    ):
        y = 0.525 - i * 0.081
        ax.text(0.335, y, label, size=12.8, color="white")
        digits = 6 if i < 2 else 2
        for x, name in ((0.433, "M2v3"), (0.537, "B2")):
            ax.text(x, y, f"{runs[name]['full'][metric]:.{digits}f}", color="white", size=12.7)
        ax.text(
            0.638,
            y,
            interval(diff[metric], metric, signed=True),
            color=accent if i < 2 else "#ffc591",
            size=12.2,
            weight="bold",
        )
    ax.text(
        0.335,
        0.182,
        f"One seed  ·  {r['full_n']:,} test jets  ·  paired resamples  ·  R50 and R30 measure rejection\n"
        f"Recorded hours   {r['seconds']/3600:.2f} ours vs {runs['B2']['seconds']/3600:.2f} widened baseline",
        size=11,
        color="#bfd3eb",
    )
    ax.add_patch(Rectangle((0, 0), 1, 0.12, facecolor="#183956"))
    ax.text(
        0.052,
        0.048,
        f"ΔR50 interval above zero at {data['precision']['length'] * data['precision']['blocks']:,} draws. Split overlap and a failed shuffle control limit the claim.",
        size=12.4,
        weight="bold",
        color="white",
    )
    save(fig, "x_twitter_summary")


def poster(data):
    """Conference layout connects the design to an example and uncertainty for both samples."""
    fig, ax = canvas((17, 11))
    r, b, q, c = [data["runs"][k] for k in ("M2v3", "B2", "M4a", "C1a")]
    pair = data["pairs"]["B2"]
    ax.add_patch(Rectangle((0, 0.833), 1, 0.167, facecolor=INK))
    ax.text(
        0.036,
        0.927,
        "Rest-frame pair features and vector–scalar coupling for jet tagging",
        size=24,
        color="white",
        weight="bold",
    )
    ax.text(
        0.036,
        0.868,
        "Libor “Burny” Burian     /     Hypercurious Lab     /     burian.lib@gmail.com      •      Exploratory study on simulated jets",
        color="#bcdfef",
        size=15,
    )
    ax.text(
        0.036,
        0.78,
        "01    Can a jet’s internal geometry improve classification?",
        color=TEAL,
        weight="bold",
        size=17,
    )
    ax.text(
        0.036,
        0.731,
        f"Top and QCD jets   →   {r['config']['model']['num_blocks']} attention blocks   →   two logits   →   validation selection   →   frozen test scores",
        color=SLATE,
        size=14,
    )
    s = r["samples"][1]
    event = fig.add_axes((0.035, 0.415, 0.175, 0.251))
    jet(event, s, 0.98, 3.2)
    event.set(xlabel="Δη", ylabel="Δφ (rad)")
    ax.text(
        0.042,
        0.35,
        f"True top  ·  {s['jet_mass']:.1f} GeV  ·  row {s['index']}",
        color=SLATE,
        size=12,
    )
    ax.text(0.242, 0.66, "02    Same Top test jets", color=TEAL, size=16, weight="bold")
    for x, label in [
        (0.242, "Fit"),
        (0.345, "Params"),
        (0.44, "AUC"),
        (0.53, "NLL"),
        (0.62, "R50"),
        (0.70, "R30"),
    ]:
        ax.text(x, 0.604, label, size=13, color=SLATE)
    for y, row, key in [(0.556, r, "M2v3 (ours)"), (0.508, b, "B2 (prior)")]:
        m = row["full"]
        for x, label in zip(
            (0.242, 0.345, 0.44, 0.53, 0.62, 0.70),
            (
                key,
                f"{row['params'] / 1e6:.3f}M",
                f"{m['roc_auc']:.5f}",
                f"{m['nll']:.5f}",
                f"{m['r50']:.1f}",
                f"{m['r30']:.1f}",
            ),
            strict=True,
        ):
            ax.text(x, y, label, size=12.4 if x == 0.242 else 14, weight="bold")
    ax.text(
        0.242,
        0.442,
        "Our gates and rest-frame bias extend Petitjean et al.’s L-GATr-slim.\nWe widened the baseline. Both use the same optimizer and horizon.\nOurs took longer to train. Tuning and compute budgets differ.",
        size=13.2,
        color=SLATE,
        linespacing=1.55,
        va="top",
    )
    ax.axvline(0.772, ymin=0.342, ymax=0.679, color=LINE, linewidth=1.6)
    ax.text(0.794, 0.66, "03    Separate QG fit", color=VIOLET, size=15, weight="bold")
    compare = data["qg"].get("comparison")
    prior = compare["slim"] if compare else {}
    lines = ["M4a (ours) vs slim (prior)"]
    for metric, title, d in (("roc_auc", "AUC", 5), ("nll", "Loss", 5), ("r50", "R50", 2), ("r30", "R30", 2)):
        base = f"{prior[metric]:.{d}f}" if prior else "pending"
        lines.append(f"{title}   {q['full'][metric]:.{d}f} vs {base}")
    baseline = data["qg"]["sources"]["pythia"]["count_auc"]
    lines += [f"Count AUC   {baseline:.5f}", "Pythia · particle ID"]
    ax.text(
        0.794,
        0.604,
        "\n".join(lines),
        color=SLATE,
        size=12,
        va="top",
        linespacing=1.46,
    )
    ax.add_patch(Rectangle((0.03, 0.07), 0.94, 0.237, facecolor="#ecf4f8"))
    ax.text(
        0.044,
        0.263,
        f"04    M2v3 (ours) − B2 (prior)   /   paired 95% CI, {r['replicates']:,} draws",
        size=14.5,
        color=BLUE,
        weight="bold",
    )
    for i, (metric, label) in enumerate(
        [("nll", "Log loss"), ("roc_auc", "AUC"), ("r50", "R50"), ("r30", "R30")]
    ):
        y = 0.217 - i * 0.039
        ax.text(0.044, y, label, size=12.7)
        ax.text(0.133, y, interval(pair["full"][metric], metric, signed=True), size=12.5, color=INK)
        ax.text(
            0.390, y, interval(pair["filtered"][metric], metric, signed=True), size=12.5, color=TEAL
        )
    ax.text(0.661, 0.263, "05    Limits", size=14.5, weight="bold", color=ORANGE)
    ax.text(
        0.661,
        0.218,
        f"One training seed. Ranking and loss improve.\nΔR50 CI above zero at {data['precision']['length'] * data['precision']['blocks']:,} draws.\nShuffled-label AUC {c['full']['roc_auc']:.4f} fails the control.\nNo test of the pretrained track.",
        color=INK,
        va="top",
        size=12.5,
        linespacing=1.62,
    )
    ax.text(
        0.035,
        0.031,
        f"Full sample (navy) {r['full_n']:,}   /   after overlap exclusions (green) {r['filtered_n']:,}   •   github.com/BurnyCoder/collider-physics-machine-learning",
        color=SLATE,
        size=12,
    )
    save(fig, "neurips_poster")


def validation_controls(c):
    """Show conditional uncertainty, direction and loss scale without picking a winner."""
    import math

    from .control_reports import BAND, LAST, finished

    if not finished(c):
        return
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 6.7), gridspec_kw={"width_ratios": [1.3, 0.92, 1]})
    title(
        fig,
        "Our controls  /  do random training targets force chance ranking?",
        "Top validation panel B  /  rows outside checkpoint selection  /  bars show 95% jet intervals at fixed weights",
    )
    fig.subplots_adjust(left=0.158, right=0.962, bottom=0.181, top=0.762, wspace=0.18)
    steps = c["steps"]
    by_id = {r["cell"]: r for r in finished(c)}
    items = c["schedule"]
    handles = []
    for color, shape, label in zip(
        (SLATE, VIOLET, TEAL),
        ("o", "s", "D"),
        ("Before training", f"{steps[1]:,} steps", f"{steps[-1]:,} steps"),
        strict=True,
    ):
        handles.append(Line2D([], [], marker=shape, color=color, label=label, markersize=6))
    for j, ax in enumerate(axes):
        ax.set_ylim(len(items) - 0.43, -0.57)
        ax.tick_params(length=0, pad=7, labelsize=10)
        ax.set_yticks(
            range(len(items)),
            [f"{i['cell']}     {i['seed']:>2}   /   {i['perm']}" for i in items] if not j else [],
        )
        ax.set_title(
            ("ROC AUC", "Δ log loss  /  nats", "Fitted only  /  10⁻³ nats")[j],
            loc="left",
            fontsize=12,
            pad=8,
        )
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=LINE, linewidth=0.85)
        if not j:
            ax.axvspan(*BAND, color="#e2ecf6", lw=0)
        ax.axvline(0 if j else 0.5, color=SLATE, lw=1, linestyle=(0, (4, 3)), zorder=1)
        for k, item in enumerate(items):
            if k:
                ax.axhline(k - 0.5, lw=0.7, color=LINE, zorder=-1)
            r = by_id.get(item["cell"])
            if not r:
                ax.text(
                    0.02,
                    k,
                    "Pending",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    color=SLATE,
                    fontsize=9,
                )
                continue
            for z, (step, off) in enumerate(zip(steps, (-0.245, 0, 0.245), strict=True)):
                # The rightmost panel magnifies the two fitted losses. Preserve the full scale beside it.
                if j == 2 and not z:
                    continue
                ci = r["assessment"][str(step)]["bootstrap"]["nll" if j else "roc_auc"]
                x, lo, hi = [
                    (ci[f] - (math.log(2) if j else 0)) * (1000 if j == 2 else 1)
                    for f in ("estimate", "ci95_low", "ci95_high")
                ]
                if j == 0 and step == r["selection"]["selected"]:
                    ax.plot(x, k + off, "o", ms=10, mfc="none", mec=INK, mew=1)
                handle = handles[z]
                ax.plot(
                    x,
                    k + off,
                    marker=handle.get_marker(),
                    ms=5,
                    color=handle.get_color(),
                    mec="white",
                    mew=0.45,
                )
                # Draw the interval over the estimate so narrow bars are not hidden by its marker.
                ax.plot([lo, hi], [k + off] * 2, color=INK, lw=0.9, solid_capstyle="butt")
                ax.plot([lo, hi], [k + off] * 2, "|", color=INK, ms=3.0, mew=0.65)
        if j:
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.ticklabel_format(axis="x", useOffset=False, style="plain")
            ax.margins(x=0.12)
        else:
            ax.set_xlim(0, 1)
    fig.text(0.035, 0.779, "Cell   Seed / Perm.", color=SLATE, fontsize=10)
    handles.append(Line2D([], [], marker="o", mfc="none", mec=INK, ls="none",
                          label="Selected on panel A", markersize=9))
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.175, 0.795),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.045,
        0.073,
        f"Shading marks the original {BAND[0]:.2f}–{BAND[1]:.2f} band. Δ log loss subtracts ln 2 per jet. Negative favors the model. Right panel magnifies the fitted losses.",
        fontsize=10,
        color=SLATE,
    )
    fig.text(
        0.045,
        0.034,
        f"Cells vary training seed or label permutation. Cell 1 is shared. The primary endpoint is step {int(LAST):,}, regardless of which state panel A selected.",
        fontsize=10,
        color=SLATE,
    )
    save(fig, "validation_controls")


def conditional_auc(data):
    """Keep the eligible population fixed across each plotted comparison."""
    from .sensitivity import BINS, LABEL

    result = data["inputs"]["conditional"]
    fig = plt.figure(figsize=(13.5, 7.6))
    title(
        fig, "How well do the scores rank jets of similar mass and multiplicity?",
        "Filtered test jets  /  post hoc comparison  /  at least 50 jets per class in each retained bin",
    )
    ax = fig.add_axes([0.175, 0.175, 0.32, 0.565])
    groups = []
    for task, name in (("top", "Top"), ("qg_exp", "QG")):
        values = result[task]["joint"]
        for key in values["pooled"]:
            if key != "difference":
                model = credited(key) if key in data["runs"] else LABEL.get(key, key)
                groups.append((name, model, values["pooled"][key], values["adjusted"][key]))
    ax.axvline(0.5, color=SLATE, linestyle="--", linewidth=1.1)
    ax.set_xlim(0.40, 1.01)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1])
    ax.set_ylim(len(groups) - 0.45, -0.65)
    labels = []
    for i, (name, label, pooled, adjusted) in enumerate(groups):
        labels.append(label)
        if i and groups[i - 1][0] != name:
            ax.axhline(i - 0.5, color=SLATE, lw=0.8)
        if i == 0 or groups[i - 1][0] != name:
            ax.text(-0.49, i, name, transform=ax.get_yaxis_transform(), weight="bold", va="center")
        ax.plot([pooled["auc"], adjusted["auc"]], [i - 0.09, i + 0.09], lw=1.0, color=SLATE)
        for item, x, offset, c, marker in ((pooled, 1.13, -0.09, BLUE, "o"), (adjusted, 1.355, 0.09, ORANGE, "D")):
            mid = item["auc"]
            lo, hi = item["interval"] or (mid, mid)
            ax.errorbar(
                mid, i + offset, xerr=[[mid - lo], [hi - mid]], color=c, fmt=marker,
                markersize=4.2, lw=1.1, capsize=2, zorder=3,
            )
            ax.text(
                x, i, f"{mid:.4f}", transform=ax.get_yaxis_transform(),
                color=c, ha="center", va="center", fontsize=10, family="monospace",
            )
    ax.set_yticks(range(len(labels)), labels, fontsize=10)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set_xlabel("ROC AUC   ·   chance = 0.5", labelpad=5)
    for x, name, c in ((1.13, "Pooled", BLUE), (1.355, "Within", ORANGE)):
        ax.text(x, 1.02, name, transform=ax.transAxes, ha="center", fontsize=10, color=c, weight="bold")
    fig.text(0.04, 0.803, "Same eligible rows  /  10 GeV × 5 particles", size=12, weight="bold")
    fig.text(0.04, 0.752, "●  Pooled across bins", color=BLUE, size=10)
    fig.text(0.20, 0.752, "◆  Within bins, weighted by signal count", color=ORANGE, size=10)
    delta = fig.add_axes([0.69, 0.175, 0.275, 0.56])
    fig.text(0.69, 0.803, "Top  /  M2v3 (ours) − B2 (prior)", size=11.5, weight="bold")
    fig.text(0.69, 0.752, "Within-bin differences  ·  95% intervals", size=10, color=SLATE)
    delta.axvline(0, color=SLATE, lw=1)
    delta.set_ylim(-0.6, 3.25)
    delta.set_yticks([])
    delta.set_xlabel("Difference in ROC AUC", labelpad=5)
    delta.xaxis.set_major_locator(MaxNLocator(5))
    for i, (key, title_text) in enumerate(BINS.items()):
        group = result["top"][key]
        est = group["adjusted"]["difference"]
        lo, hi = est["interval"]
        mid, y = est["auc"], 2.23 - 1.30 * i
        delta.errorbar(mid, y, xerr=[[mid - lo], [hi - mid]], color=TEAL, fmt="o", capsize=4, lw=2)
        for line, dy, c, size in (
            (f"{title_text}   {mid:+.5f}", 0.64, INK, 10.5),
            (" / ".join(f"{n:,}" for n in group["included"]) + "  background / signal", 0.35, SLATE, 9.5),
        ):
            delta.text(0.075, y + dy, line, va="center", transform=delta.get_yaxis_transform(),
                       color=c, fontsize=size, bbox={"facecolor": "white", "pad": 1.3, "edgecolor": "none"})
    delta.margins(x=0.05)
    for axis in (ax, delta):
        axis.set_axisbelow(True)
        axis.grid(axis="x", color=LINE, linewidth=0.8)
        axis.spines[["top", "left", "right"]].set_visible(False)
    fig.text(0.04, 0.05,
             "Pointwise 95% normal intervals condition on fitted scores and samples. Some are narrower than the symbols.",
             color=SLATE, fontsize=10)
    save(fig, "conditional_auc")



def probe_controls(records):
    """Keep negative scores, zero and the upper bound on the same axis in every panel."""
    if not records:
        return
    fields = [("jet_mass", "Jet mass"), ("tau32", "Local τ₃ / τ₂"), ("kt_tau32", "FastJet τ₃ / τ₂")]
    series = [
        ("fixed", "Ridge, penalty one", "o", TEAL),
        ("permuted", "Permuted validation targets", "^", ORANGE),
        ("constant", "Validation mean", "s", BLUE),
    ]
    fig, axes = plt.subplots(1, len(fields), figsize=(12.8, 3.2 + 0.65 * len(records)), sharex=True)
    title(fig, "Which jet properties are accessible to a linear model?",
          "Test R² on retained rows. Fit and scale on validation only. The targets and sample sizes differ across panels.")
    height = fig.get_figheight()
    fig.subplots_adjust(left=.19, right=.965, top=1-1.42/height, bottom=1.08/height, wspace=.12)
    # Distinct markers and vertical offsets keep the two negative controls separable at zero.
    labels = [f"{credited(k)}  ·  {'Top' if d['task'] == 'top' else 'QG'}" for k, d in records.items()]
    lo = 0.0
    for ax, (field, label) in zip(axes, fields, strict=True):
        ax.set_title(label, fontsize=12, weight="bold", pad=10)
        ax.set_ylim(len(labels)-.5, -.5)
        ax.set_yticks(range(len(labels)), labels if ax is axes[0] else [""] * len(labels))
        ax.tick_params(axis="both", length=0, pad=6, labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=LINE, linewidth=.8)
        ax.spines["left"].set_visible(False)
        ax.axvline(0, color=SLATE, ls="--", linewidth=1)
        for i, d in enumerate(records.values()):
            if i:
                ax.axhline(i-.5, color=LINE, linewidth=.8)
            for j, (mode, _, marker, color) in enumerate(series):
                row = d["scores"][field][mode]
                lower, upper = row["ci95"]
                lo = min(lo, lower, row["estimate"])
                y = i + .265 * (j-1)
                ax.hlines(y, lower, upper, color=color, linewidth=2)
                ax.plot(row["estimate"], y, marker=marker, markersize=5, color=color)
    axes[0].set_xlim(min(-.22, lo - .04), 1.03)
    handles = [
        Line2D([0], [0], color=color, marker=marker, label=name, markersize=6)
        for _, name, marker, color in series
    ]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, .52/height), ncol=3, frameon=False)
    fig.text(.04, .11/height,
             "Pointwise 95% test bootstrap intervals hold the readout and encoder fixed. Some intervals are narrower than their markers.",
             color=SLATE, fontsize=10)
    save(fig, "probe_controls")


def ablation(records):
    """Plot all factorial and half-strength contrasts. Give each network a marked loss axis."""
    from .ablations import label

    if not records:
        return
    order = ["pair", "sv", "vs", "pair+sv", "pair+vs", "sv+vs", "pair+sv+vs",
             "half_pair", "half_sv", "half_vs"]
    fig, grid = plt.subplots(1, len(records), figsize=(12.7, 5.85), squeeze=False)
    title(fig, "Do the fitted networks rely on the added components?",
          "Raw log loss after the edit minus intact loss on the same retained validation jets. Positive values mean worse predictions.")
    fig.subplots_adjust(left=.18, right=.96, top=.75, bottom=.22, wspace=.28)
    for j, (model, record) in enumerate(records.items()):
        ax = grid[0, j]
        task = "Top" if record["source"]["task"] == "top" else "QG"
        ax.set_title(f"{credited(model)}  ·  {task}", fontsize=10.6, weight="bold", pad=10)
        ax.set_yticks(range(len(order)), list(map(label, order)) if not j else [""]*len(order))
        ax.set_ylim(len(order)-.5, -.5)
        ax.set_axisbelow(True)
        ax.axvline(0, color=SLATE, ls="--", linewidth=1)
        ax.grid(axis="x", linewidth=.7, color=LINE)
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=10)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.ticklabel_format(axis="x", useOffset=False, scilimits=(-2, 3))
        for i, key in enumerate(order):
            change = record["scores"]["states"][key]["difference"]
            low, high = change["ci95"]
            color, symbol = (TEAL, "o") if i < 3 else (BLUE, "s") if i < 7 else (VIOLET, "^")
            ax.hlines(i, low, high, color=color, linewidth=2)
            ax.plot(change["estimate"], i, symbol, color=color, markersize=5)
            ax.plot([low, high], [i, i], "|", color=color, markersize=6)
        for y in (2.5, 6.5):
            ax.axhline(y, color=LINE, linewidth=.9)
        ax.margins(x=.12)
    fig.text(.04, .081, "Δ loss (nats per jet)  ·  Separate horizontal scales  ·  Circle = single removal     Square = joint removal     Triangle = half strength",
             fontsize=10.4, weight="bold")
    fig.text(.04, .032, "Pointwise 95% normal intervals condition on each model and class counts. Smaller intervals can be hidden by markers.",
             color=SLATE, fontsize=10)
    save(fig, "ablation")


def early_training(d):
    """Keep all sampled updates separate and align endpoints within the same seed."""
    if not d["records"]:
        return
    fig, axes = plt.subplots(1, 5, figsize=(14.6, 4.65), width_ratios=(1, 1, 1, 1, 2.45))
    fig.subplots_adjust(left=.06, right=.985, bottom=.22, top=.66, wspace=.28)
    title(
        fig, "Top tagging after a fixed number of updates",
        f"Lines join sampled training steps  ·  one line per fit  ·  dots show raw validation loss after {d['steps']:,} "
        "updates  ·  lower is better",
    )
    styles = [(TEAL, "o"), (VIOLET, "s"), (ORANGE, "^"), (BLUE, "D")]
    end = axes[-1]
    for i, (arm, label) in enumerate(d["arms"].items()):
        color, marker = styles[i]
        ax = axes[i]
        if i:
            ax.sharey(axes[0])
            ax.tick_params(labelleft=False)
        fits = [r for r in d["records"] if r["arm"] == arm]
        ax.set_title(label, loc="left", fontsize=11, weight="bold", color=color, pad=10)
        for r in fits:
            ax.plot(
                [x["step"]/1000 for x in r["log"]], [x["loss_total"] for x in r["log"]],
                color=color, lw=1.2, alpha=.68 if len(fits) > 1 else 1.,
            )
            # A small offset separates the four treatments at each discrete block.
            end.scatter(
                r["block"]+.16*(i-1.5), r["values"]["nll"], s=51,
                marker=marker, color=color, edgecolor="white", lw=.65, zorder=3,
            )
        if not fits:
            ax.text(.5, .5, "Pending", ha="center", color=SLATE, transform=ax.transAxes)
        ax.set_xlim(0, d["steps"]/1000)
        ax.set_xticks([0., d["steps"]/2000, d["steps"]/1000])
        ax.grid(axis="y", color=LINE)
        ax.set_xlabel(f"{len(fits)} fit" + ("" if len(fits) == 1 else "s"))
        ax.scatter(.5, 1.24, transform=ax.transAxes, marker=marker, color=color, clip_on=False, s=48)
    axes[0].set_ylabel("Training loss (nats / jet)")
    fig.text(.333, .044, "Optimizer updates (thousands)", ha="center", color=SLATE)
    # Keep the independent validation scale explicit and leave missing blocks empty.
    end.set_title("Validation loss (nats / jet)", fontsize=11, weight="bold", pad=10)
    end.set_xticks(range(1, len(d["seeds"])+1))
    end.set_xlim(.5, len(d["seeds"])+.5)
    end.set_xlabel("Seed block in execution order")
    end.grid(axis="y", color=LINE)
    for block in range(2, len(d["seeds"])+1, 2):
        end.axvspan(block-.5, block+.5, color=LINE, alpha=.28, zorder=-1)
    save(fig, "early_top")


def render(data):
    """Generate all scientific graphics. The dashboard screenshot is a captured UI record."""
    from . import qg_figures

    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": SLATE,
            "axes.edgecolor": LINE,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "axes.titlecolor": INK,
        }
    ):
        for dataset in ("top", "qg_exp"):
            rejection(data, dataset)
        contrasts(data)
        curves(data)
        examples(data)
        architecture(data)
        summary(data)
        poster(data)
        validation_controls(data["controls"])
        conditional_auc(data)
        probe_controls(data["probe_check"]["records"])
        ablation(data["ablations"]["records"])
        qg_figures.render(data)
        early_training(data["early"])
