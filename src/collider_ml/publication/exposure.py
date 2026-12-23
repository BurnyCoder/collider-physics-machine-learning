"""Separate observed epoch labels, reconstructed row visits and validation comparisons."""

from collider_ml.evaluation.legacy_exposure import history, passes

from .attribution import label
from .tables import table

KEYS = ("M2v3", "B2", "B1")


def verified(d, records):
    """Check all event epochs, generator comparisons, histogram totals and step budgets."""
    n = sum(d["splits"]["top"]["splits"]["train"]["class_counts"])
    results = {}
    for key in KEYS:
        source, r = records[key]["source"], records[key]["reconstruction"]
        log, run = d["logs"][key], d["runs"][key]
        train = run["config"]["training"]
        batch = train["batch_size"] * train["grad_accum_steps"]
        last = log["best_step"]
        changed = history(n, batch, log, source["epochs"])
        plan = passes(n, batch, last, log["resumed_at"])
        sizes = [(b-a+1)*batch for a, b, _ in plan]
        full = n // batch * batch
        partial = [s for s in sizes if s != full]
        match = source["end_state_sha256"] == r["reconstructed_sha256"]
        visits = r["visits"]
        if (source["telemetry_sha256"] != log["telemetry_sha256"]
                or source["best_checkpoint_sha256"] != log["best_checkpoint_sha256"]
                or n != r["rows"] or batch != r["batch"] or last != run["best_step"]
                or n // batch != r["steps_per_pass"] or n % batch != r["dropped"]
                or changed != r["epoch_disagreements_if_continuous"]
                or partial != r["partial"] or sizes.count(full) != r["complete"]
                or match != r["agrees"] or not match
                or r["continuous_agrees"] != (not log["resumed_at"])
                or sum(visits) != n or len(visits) > len(sizes)+1
                or any(type(v) is not int or v < 0 for v in visits)
                or sum(i*v for i, v in enumerate(visits)) != last*batch
                or r["rotation_changed_visits"] <= 0):
            raise ValueError(f"Inconsistent published exposure for {key}")
        results[key] = r
    a, b = results["M2v3"]["partial"]
    if (a*b/n != results["M2v3"]["expected_intersection"]
            or len({d["runs"][k]["prefix"] for k in KEYS}) != 1
            or len({results[k]["batch"] for k in KEYS}) != 1):
        raise ValueError("Check comparability of Top validation and training batches")
    return results


def row_at(d, key, step):
    """Read the unique validation event at an update without changing selection."""
    row, = [v for v in d["logs"][key]["validation"] if v["step"] == step]
    return row


def compact(d):
    """Put the training imbalance and the last pre-resume observation beside the test results."""
    r = d["exposure"]
    step, = d["logs"]["M2v3"]["resumed_at"]
    endpoint = d["logs"]["M2v3"]["best_step"]
    if endpoint != d["logs"]["B2"]["best_step"]:
        raise ValueError("Selected update counts no longer match")
    top = max(len(v["visits"]) - 1 for v in r.values())
    counts = [v["visits"][top] if top < len(v["visits"]) else 0 for v in r.values()]
    losses = [row_at(d, k, step)["val_loss"] for k in KEYS]
    return (
        f"**Training differed.** Both selected models reached {endpoint:,} updates. "
        f"{label('M2v3')} restarted after update {step:,} and reshuffled midway through a pass. "
        f"Our [reconstruction](reports/reviews/training-records.md) implies {counts[0]:,} training "
        f"rows seen {top} times by {label('M2v3')} versus {counts[1]:,} by {label('B2')}. "
        "Exact row histories were never logged. Just before the restart, validation log loss "
        f"was already lower for {label('M2v3')} ({losses[0]:.5f}) than for {label('B2')} "
        f"({losses[1]:.5f}) or {label('B1')} ({losses[2]:.5f}). The restart’s effect on the "
        "final gap is unknown."
    )


def full(d):
    """Use all comparable logs. No new test scores or post hoc checkpoint choices."""
    r, logs = d["exposure"], d["logs"]
    main = r["M2v3"]
    a, b = main["partial"]
    step, = logs["M2v3"]["resumed_at"]
    shifts = main["epoch_disagreements_if_continuous"]
    visits = [i for i in range(max(len(r[k]["visits"]) for k in KEYS))
              if any(i < len(r[k]["visits"]) and r[k]["visits"][i] for k in KEYS)]
    rows = []
    for k in KEYS:
        x = r[k]
        rows.append([
            label(k), f"{logs[k]['best_step']:,}", x["complete"],
            " + ".join(f"{p:,}" for p in x["partial"]),
            *(f"{x['visits'][i]:,}" if i < len(x["visits"]) else "0" for i in visits),
        ])
    before = [row_at(d, k, step) for k in KEYS]
    lines = []
    for event in logs["M2v3"]["validation"]:
        s = event["step"]
        vals = [row_at(d, k, s) for k in KEYS]
        lines.append([
            f"{s:,}" + (" †" if s == step else ""),
            *[f"{v['val_loss']:.5f}" for v in vals], *[f"{v['val_roc_auc']:.6f}" for v in vals],
        ])
    return "\n\n".join([
        "## Did the selected checkpoints visit the same training rows equally often?",
        "No. [Plan](training-order-plan.md) · [Epoch labels and state digests](../../results/_top_epochs.json) · "
        "[Extraction and independent loader check](../../scripts/check_epoch_history.py) · "
        "[Reconstruction](../../src/collider_ml/evaluation/legacy_exposure.py)",
        f"**Observed.** At step {step:,} M2v3 resumed inside a training pass. Neither baseline "
        "resumed. The historical loop kept the epoch number but started a new permutation. "
        f"All {sum(len(logs[k]['training']) for k in KEYS):,} training and "
        f"{sum(len(logs[k]['validation']) for k in KEYS):,} validation epoch labels agree with "
        f"that behavior. Continuing the unfinished iterator would disagree at {len(shifts)} "
        f"training observations for M2v3, first at update {shifts[0]:,}, and none for either baseline.",
        f"**Derived.** The sampler drew without replacement from {main['rows']:,} row indices. "
        f"Each full pass made {main['steps_per_pass']:,} updates of {main['batch']} jets and "
        f"dropped {main['dropped']} rows. M2v3 drew two partial permutations. Under independent "
        f"uniform draws these would share {a:,} × {b:,} / {main['rows']:,} ≈ "
        f"{main['expected_intersection']:,.1f} rows on average. This expectation ignores omissions in "
        "the full passes. Different row indices can also contain [duplicate jets](../../docs/datasets.md).",
        "**Conditional reconstruction through each selected step.** The rightmost columns count "
        "training row indices visited exactly that many times across all passes. B1 also selected "
        "an earlier checkpoint. The variation in the low tail reflects the omitted final batches.",
        table(["Fit", "Selected step", "Full passes", "Partial rows", *(f"{i} visits" for i in visits)], rows),
        "**Evidence and limits.** After seeded initialization and the documented iterator draws, "
        "the final PyTorch CPU generator states match the selected checkpoints for all three fits. "
        "Continuing the interrupted permutation fails for M2v3. Rotating every permutation by one "
        "position preserves the generator states yet changes visit counts for "
        + ", ".join(f"{r[k]['rotation_changed_visits']:,} rows ({k})" for k in KEYS)
        + ". No complete row trace survives. This reconstruction cannot establish exact order, "
        "reproduce the GPU dropout draws or estimate the effect on test accuracy. "
        "[The current trainer](../../docs/reproducibility.md) records iterator position.",
        "### Did the validation advantage first appear after the restart?",
        f"No. On the first {d['runs']['M2v3']['prefix']:,} validation jets, M2v3 already had lower "
        "loss and higher AUC than both controls immediately before the restart (†). Its R50 "
        f"({before[0]['val_r50']:.2f}) beat B2 ({before[1]['val_r50']:.2f}) but trailed B1 "
        f"({before[2]['val_r50']:.2f}) there. Rounded observations on the same development jets "
        "are correlated. These descriptive comparisons give no counterfactual for how M2v3 would "
        "have finished uninterrupted. [All logged measures](../../results/_provenance.json)",
        table(["Update", *(f"{k} loss" for k in KEYS), *(f"{k} AUC" for k in KEYS)], lines),
    ])
