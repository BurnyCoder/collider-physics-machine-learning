"""Summarize measured coverage without extrapolating process ownership of GPU usage."""

from .data import ROOT, update
from .tables import table

NAMES = {
    "qg-interrupted": "Interrupted QG attempt · prior",
    "qg-start": "QG through first quarter · prior",
    "qg-fit": "QG training · prior",
    "qg-eval": "QG assessment · prior",
    "qg-m4a": "M4a transfer · ours",
    "qg-slim": "QG transfer · prior",
    "top-replay": "Early Top validation replay · all released fits",
}


def name(tag):
    """Use experiment identifiers to match a resource record to a validation cell."""
    if tag.startswith("early-"):
        from collider_ml.evaluation.factorial import cell_spec

        from .early_comparisons import LABELS

        seed, arm = cell_spec(int(tag.removeprefix("early-")))
        return f"Top {seed} · {LABELS[arm]}"
    return NAMES.get(tag, tag)


def samples(d, prefix="", *, all_runs=False):
    """Show comparable units for every stage having a trace, including interrupted attempts."""
    rows = []
    traces = d["resources"]["traces"]
    order = [k for k in (*NAMES, *sorted(traces.keys()-NAMES.keys())) if k in traces]
    for k in order:
        if not all_runs and k not in NAMES:
            continue
        row = traces[k]
        source = f"{prefix}results/resources/"
        link = f"[{name(k)}]({source}{k}.json.gz)"
        if k == "qg-fit":
            link = f"QG training · prior [start]({source}qg-start.json.gz) + [rest]({source}qg-rest.json.gz)"
        rows.append([
            link, f"{row['count']:,}", f"{row['span']/60:.1f}", f"{row['gpu']['mean']:.1f}%",
            f"{row['used_gib']['mean']:.2f} / {row['used_gib']['max']:.2f}",
            f"{row['process_cpu']['mean']:.1f}% / {row['host_cpu']['mean']:.1f}%",
            f"{row['rss_gib']['mean']:.2f} / {row['host_ram_gib']['mean']:.2f}",
        ])
    return table(
        ["Observed windows", "Samples", "Span (min)", "GPU busy", "VRAM mean / max",
         "CPU process / host", "RAM process / host"], rows,
    )


def convergence(d):
    """Match the same scheduled checkpoints without treating them as independent measurements."""
    resource = d["resources"]
    logs = d["logs"]
    fresh = d["qg"].get("fit", {}).get("validation", resource["rows"])
    shared = {
        key: {r["step"]: r for r in logs[key]["validation"]} for key in ("M4a", "B5a")
    }
    rows = []
    for r in fresh:
        i = r["step"]
        columns = [shared["M4a"][i], r, shared["B5a"].get(i)]
        rows.append([
            f"{i:,}",
            *(f"{v['val_roc_auc']:.6f}" if v else "—" for v in columns),
            *(f"{v['val_loss']:.5f}" if v else "—" for v in columns),
            *(f"{v['val_accuracy']:.3%}" if v else "—" for v in columns),
        ])
    return table(
        ["Update", *(f"{key} · {stat}" for stat in ("AUC ↑", "Loss ↓", "Acc. ↑")
                     for key in ("M4a (ours)", "Slim (prior)", "B5a (prior, paused)"))], rows,
    )


def coverage(d):
    """Display actual start and end times instead of treating sample count as duration."""
    return table(["Run", "From (UTC)", "Through (UTC)", "Longest gap (s)", "Logical CPUs",
                  "Max process RAM", "Max host RAM"],
                 ([name(k), v["start"][:19], v["end"][:19], f"{v['max_gap']:.3f}", v["cpus"],
                   f"{v['rss_gib']['max']:.2f}", f"{v['host_ram_gib']['max']:.2f}"]
                  for k, v in d["resources"]["traces"].items()))


def context(d, prefix="reports/"):
    """Quantify the effect of using two different sampling schedules."""
    r = d["resources"]
    a, b = r["logged"], r["regular"]
    scope = (
        " For the Pythia assessment, direct sampling of the interpreter began partway through validation. "
        "The observation window includes bootstrap calculations."
        if "qg-eval" in r["traces"] else ""
    )
    return (
        f"Through validation at update {r['through']:,} of {r['steps']:,} in the fresh QG baseline (prior), "
        f"median whole-GPU activity was {b['gpu']['median']:g}% at {b['count']:,} regular samples "
        f"versus {a['median']:g}% at {a['count']:,} optimizer logs. The two schedules observe different "
        "parts of the workload. Memory is in GiB. The table gives mean GPU activity, CPU and RAM. "
        "CPU and RAM cover the model process "
        "and the whole host. GPU use includes other processes. The observation span omits startup "
        f"or shutdown time outside sampling.{scope}"
        + (f" [Timing, hardware and validation scores]({prefix}experiments/resource-use.md)"
           if prefix is not None else "")
    )


def render(d):
    """Keep reading coverage separate from the elapsed training time and extra cost."""
    r = d["resources"]
    limit = (
        "The completed trajectory includes the earlier published snapshot. "
        "[Final training record](../../results/qg_followup/fit.json)"
        if "fit" in d["qg"] else
        f"Snapshot through {r['cutoff'][:19]} UTC. The final validation selection and all new "
        "model test scores are pending. These early measurements cannot decide the hypothesis."
    )
    update(ROOT/"reports/experiments/resource-use.md", {
        "summary": context(d, None) + "\n\n" + samples(d, "../../", all_runs=True),
        "coverage": coverage(d),
        "curves": limit + "\n\n" + convergence(d),
    })
