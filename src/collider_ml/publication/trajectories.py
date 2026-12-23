"""Interpret the pre- and post-scheduler logs without treating restarts as new seeds."""

from math import isclose

import yaml

from collider_ml.evaluation.evidence import optimizer_rate, scheduler_rate

from .data import PAUSED, REPO, ROOT, read
from .exposure import full
from .tables import table


def segments(events):
    """Keep both observations at a repeated step, on different line segments."""
    part = []
    for row in events:
        if part and row["step"] <= part[-1]["step"]:
            yield part
            part = []
        part.append(row)
    if part:
        yield part


def check_old(cfg, logs):
    """Check all stored rates, counting those compatible with either convention."""
    ambiguous = 0
    for step, _, rate in logs:
        if not isclose(rate, scheduler_rate(cfg, step), rel_tol=1e-12):
            raise ValueError(f"Different historical post-update rate at step {step}")
        ambiguous += isclose(rate, optimizer_rate(cfg, step), rel_tol=1e-12)
    return ambiguous


def common_prefix(old, new):
    """Only compare corresponding recorded losses up to the end of the shorter log."""
    n = min(len(old), len(new))
    first = None
    length = 0
    for (a, x, _), (b, y) in zip(old[:n], new[:n], strict=True):
        if a != b:
            raise ValueError("Misaligned QG training logs")
        if first is None:
            if x == y:
                length += 1
            else:
                first = a
    return n, length, first


def schedule_table(d, files):
    """Compare recorded rates with the corresponding YAML and the PyTorch update order."""
    rows = []
    for key, record in d["logs"].items():
        run = PAUSED[key] if key in PAUSED else d["runs"][key]["id"]
        cfg = yaml.safe_load((ROOT/"configs"/files[run]).read_bytes())
        training = record["training"]
        ambiguous = check_old(cfg, training)
        step, _, rate = training[0]
        repeats = len(training)-len({s for s, _, _ in training})
        rows.append([
            f"[{key}](../../configs/{files[run]})", f"{len(training):,}", repeats, ambiguous,
            f"{optimizer_rate(cfg, step):.7g}", f"{rate:.7g}",
            ", ".join(f"{s:,}" for s in record["resumed_at"]) or "—",
        ])
    return table(
        ["Historical fit", "Rows", "Repeated steps", "Ambiguous rates", "First applied¹",
         "First logged", "Resume points"], rows,
    )


def fresh(d):
    """Compare the paused and fresh runs without using the earlier trajectory for selection."""
    old = d["logs"]["B5a"]
    r = d["resources"]
    f = d["qg"].get("fit", {})
    train = f.get("train", r["train"])
    val = f.get("validation", r["rows"])
    n, matched, first = common_prefix(old["training"], train)
    fields = ("val_loss", "val_accuracy", "val_roc_auc", "val_r50", "val_r30", "val_ece_raw")
    shared = {s["step"]: s for s in old["validation"]}
    checks = [(s, shared[s["step"]]) for s in val if s["step"] in shared]
    identical = [x["step"] for x, y in checks if all(x[k] == y[k] for k in fields)]
    snapshot = "qg_followup/fit.json" if f else "resources/qg-progress.json"
    status = (
        f"The first different logged loss was at update {first:,}." if first is not None
        else "All available logged losses agree."
    )
    return (
        f"Through the [available fresh logs](../../results/{snapshot}), "
        f"{n:,} training entries share their update index with paused B5a. The first {matched:,} "
        f"consecutive losses agree at recorded precision. {status} "
        f"At {len(identical)} of {len(checks)} common validation updates all {len(fields)} logged "
        "statistics agree at saved precision (loss, accuracy, AUC, R50, R30, ECE). "
        "Equality of rounded values cannot establish identical weights or row order. "
        "[Side-by-side histories](../experiments/resource-use.md)."
    )


def report(d, files):
    """Rebuild the diagnostic directly from the ordered event streams."""
    controls = d["controls"]["records"]
    cfg = d["runs"]["M4a"]["config"]
    history = read("qg_followup/fit" if "fit" in d["qg"] else "resources/qg-progress")["history"]
    counts = []
    for recipe, log in [(cfg, history), *((r["config"], r["events"]) for r in controls)]:
        rows = [r for r in log if "lr" in r]
        if not rows or any(not isclose(r["lr"], optimizer_rate(recipe, r["step"]), rel_tol=1e-12)
                           for r in rows):
            raise ValueError("Unexpected applied rate in a follow-up")
        counts.append(len(rows))
    key = "M2v2"
    old = d["logs"][key]
    chunks = list(segments(old["validation"]))
    rollback, = old["resumed_at"]
    (first, last) = chunks
    if first[-1]["step"] != last[0]["step"]:
        raise ValueError("Check the two historical attempts")
    return "\n\n".join([
        "# How to read the training records",
        full(d),
        "## Learning rates",
        f"The [original logger]({REPO}/blob/ca25ec4/src/collider_ml/training/trainer.py#L568-L583) "
        "wrote the first parameter group's learning rate after advancing the schedule. At the "
        "last step this value can be unused. Every [archived rate](../../results/_provenance.json) "
        "agrees with that convention. A rate is ambiguous if both the current and next value agree "
        "with the record at relative tolerance 1e-12. Row counts include repeated step indices.",
        schedule_table(d, files),
        "¹ First applied is the rate implied by the configured schedule at the first logged update. "
        "The historical logs do not independently establish each update or the rates of auxiliary "
        "groups. At one-based step $s$, [LambdaLR](https://docs.pytorch.org/docs/2.11/generated/torch.optim.lr_scheduler.LambdaLR.html) "
        "uses index $s-1$ before the step and index $s$ after the [scheduler advances]"
        "(https://docs.pytorch.org/docs/2.11/optim.html#how-to-adjust-learning-rate). "
        "The [closed-form reconstruction](../../src/collider_ml/evaluation/evidence.py) is "
        "[tested against PyTorch](../../tests/test_training_records.py).",
        "The [current trainer](../../src/collider_ml/training/trainer.py) records the first group's "
        f"rate at the update. That convention matches {sum(counts[1:]):,} log entries in "
        f"[{len(controls)} validation controls](validation-controls.md) and all {counts[0]:,} "
        "available rate entries in the [fresh QG comparison](qg-comparison.md).",
        "## Multiple traces at one step",
        f"After a resume from step {rollback:,}, {key} reached update {last[0]['step']:,} again. "
        "A line between the two observations would imply an update that never occurred. "
        "The [plot](../../assets/figures/training_curves.png) keeps both attempts. "
        "The earlier branch stops at a cross. Neither value counts as a second training seed.",
        table(["At the repeated update", "Step", "Validation loss", "Accuracy", "AUC", "R50", "R30"], (
            [label, f"{r['step']:,}", f"{r['val_loss']:.5f}", f"{r['val_accuracy']:.3%}",
             f"{r['val_roc_auc']:.6f}", f"{r['val_r50']:.2f}", f"{r['val_r30']:.2f}"]
            for label, r in (("First attempt", first[-1]), ("After resume", last[0]))
        )),
        "## Does the fresh QG baseline duplicate the earlier attempt?",
        fresh(d),
        "B5a and the fresh fit use the same nominal recipe and seed. The new implementation uses a "
        "[separate generator for dummy CUDA graph inputs](../../src/collider_ml/training/cuda_graphs.py) "
        "during validation. [The restart test](../../docs/reproducibility.md) shows that the historical "
        "path can change subsequent random draws. This is a plausible contributor. The missing "
        "historical per-batch states and orders prevent attributing the observed divergence to one cause. "
        "Only the new fit enters the test comparison with M4a. The pause is preserved.",
    ])
