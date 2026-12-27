"""Report every validation-only trajectory and retain the original failed criterion."""

from statistics import median

import numpy as np
import yaml

from collider_ml.evaluation.control_records import DIRECTORY, check_record, inputs
from collider_ml.evaluation.controls import CELLS, REPEATS, SIZE, STEPS, identity

from .control_check import replay_details, replay_summary, verified_replay
from .data import COLLECTION, HUB, REPO, ROOT, write
from .tables import interval, table

REPORTS = ROOT / "reports"
MODEL = "BurnyCoder/collider-ml-validation-controls"
BAND = (0.49, 0.51)  # Original C1a descriptive band in reports/preregistration.md.
LAST = str(STEPS[-1])


def verified_controls():
    """Track actual status explicitly. A missing result never contributes an endpoint."""
    data, raw = inputs()
    records, schedule = [], []
    baseline = yaml.safe_load((ROOT / "configs/t1_c1a_top.yaml").read_bytes())
    baseline.pop("evaluation")
    starts = {}
    for i, (seed, perm) in enumerate(CELLS, 1):
        run = identity(i)
        item = {"cell": i, "run_id": run, "seed": seed, "perm": perm, "status": "Planned"}
        if (DIRECTORY / f"{run}.json").exists():
            rec = check_record(i)
            cfg = rec["config"]
            expected = {
                **baseline,
                "run_id": run,
                "seed": seed,
                "data": {**baseline["data"], "control_seed": perm},
            }
            if (
                cfg != expected
                or starts.setdefault(seed, rec["initial_state_sha256"])
                != rec["initial_state_sha256"]
            ):
                raise ValueError(f"{run} changed the settings or starting weights")
            item["status"] = "Assessed" if "assessment" in rec else "Fit frozen"
            records.append(rec)
        schedule.append(item)
    return {
        "inputs": data,
        "replay": verified_replay(records, raw["train"], MODEL),
        "schedule": schedule,
        "records": records,
        "band": list(BAND),
        "steps": list(STEPS),
    }


def finished(c):
    return [r for r in c["records"] if "assessment" in r]


def outside(auc):
    return auc < BAND[0] or auc > BAND[1]


def cohort(r):
    return r["config"]["seed"], r["config"]["data"]["control_seed"]


def endpoint(r):
    return r["assessment"][LAST]


def summary(c):
    """Report each of the two overlapping slices without pooling the common cell."""
    done = finished(c)
    first, perm = CELLS[0]
    target = [r for r in done if cohort(r)[0] == first]
    training = [r for r in done if cohort(r)[1] == perm]
    unit = "assessment" if len(done) == 1 else "assessments"
    lines = [
        f"Validation-only controls have {len(c['records'])} of {len(CELLS)} fits frozen and {len(done)} {unit} complete."
    ]
    if not done:
        lines.append(
            "The fixed endpoint is pending. This follow-up cannot change the original test decision."
        )
        return " ".join(lines)
    if len(done) == 1:
        score = endpoint(done[0])["roc_auc"]
        relation = "outside" if outside(score) else "inside"
        lines.append(
            f"The first final AUC on B was {score:.4f}, {relation} [{BAND[0]}, {BAND[1]}]."
        )
    for group, label in (
        (target, f"training seed {first}"),
        (training, f"permutation seed {perm}"),
    ):
        if len(group) > 1:
            scores = [endpoint(r)["roc_auc"] for r in group]
            count = sum(map(outside, scores))
            lines.append(
                f"At {label}, {count}/{len(scores)} final AUCs on B fell outside [{BAND[0]}, {BAND[1]}] (range {min(scores):.4f} to {max(scores):.4f})."
            )
    switches = [r for r in done if r["selection"]["selected"] != STEPS[-1]]
    deltas = [r["assessment"]["selected_minus_final"]["estimate"] for r in switches]
    lines.append(f"A selected the earlier state in {len(switches)}/{len(done)} fits.")
    if switches:
        lines.append(
            f"Among these, selection raised B AUC in {sum(v > 0 for v in deltas)}, lowered it in {sum(v < 0 for v in deltas)} and left it unchanged in {sum(v == 0 for v in deltas)}."
        )
    if len(target) >= 2:
        again = sum(outside(endpoint(r)["roc_auc"]) for r in target if r["cell"] != 1)
        if again:
            lines.append(
                "Out-of-band ranking recurred with a different shuffled target assignment and the same initialization and input order."
            )
        else:
            lines.append(
                "No additional permutation at fixed initialization has reproduced an out-of-band endpoint on B."
            )
    lines.append("The two groups share the first fit. The original C1a failure stands.")
    return " ".join(lines)


def progress(c):
    """Keep the ETA conditional on recorded stage times, separate from the original queue."""
    fits, b = c["records"], finished(c)
    remaining = len(CELLS) - len(b)
    if not remaining:
        return "The validation-only shuffled-label matrix is complete. No more runs are scheduled for that control."
    if not b:
        return "Assessment time is unmeasured. The runs are local and serial. No cloud instance is scheduled."
    seconds = (len(CELLS) - len(fits)) * median(r["fit_wall_seconds"] for r in fits)
    seconds += remaining * median(r["assessment_wall_seconds"] for r in b)
    return f"Estimated compute time remaining at the median stage duration is {seconds / 60:.1f} minutes, excluding review and publication. There is no scheduled idle wait."


def matrix(c, prefix=""):
    """Reserve a row even for pending or interrupted runs."""
    by_cell = {r["cell"]: r for r in c["records"]}
    rows = []
    for item in c["schedule"]:
        i = item["cell"]
        r = by_cell.get(i)
        assessed = r and "assessment" in r
        name = f"[{i}]({prefix}experiments/{item['run_id']}/experiment.md)" if r else i
        rows.append(
            [
                name,
                item["seed"],
                item["perm"],
                item["status"],
                r["selection"]["selected"] if r else "—",
                f"{r['fit_wall_seconds']:.1f}" if r else "—",
                f"{r['assessment_wall_seconds']:.1f}" if assessed else "—",
                interval(endpoint(r)["bootstrap"]["roc_auc"], "roc_auc") if assessed else "—",
            ]
        )
    return table(
        [
            "Cell",
            "Training seed",
            "Permutation seed",
            "Status",
            "A choice",
            "Fit s",
            "Assessment s",
            "Final B AUC [95% CI]",
        ],
        rows,
    )


def resources(records):
    """Keep sampled host and accelerator counters distinct from cumulative wall time."""
    rows = []
    for r in records:
        hw = [*r["events"], r["training"]["hardware"]]
        rows.append(
            [
                r["cell"],
                r["start_step"],
                f"{r['training']['elapsed_sec']:.1f}",
                f"{max(v['vram_peak_gb'] for v in hw):.2f}",
                f"{max(v['vram_reserved_gb'] for v in hw):.2f}",
                f"{max(v['ram_used_gb'] for v in hw):.2f}",
                f"{np.mean([v['cpu_percent'] for v in hw]):.1f}",
                r.get("assessment_hardware", {}).get("vram_peak_gb", "—"),
            ]
        )
    return table(
        [
            "Cell",
            "Resumed at",
            "Training s",
            "Peak allocated GiB",
            "Max sampled reserved GiB",
            "Host RAM GiB",
            "Mean CPU %",
            "B peak GiB",
        ],
        rows,
    )


def decision_rows(records):
    """Show the exact choice and effect without selecting a validation B winner."""
    rows = []
    for r in records:
        a = r["selection"]
        b = r.get("assessment")
        rows.append(
            [
                r["cell"],
                *(f"{a['states'][str(s)]['roc_auc']:.6f}" for s in STEPS),
                a["selected"],
                a["filtered_selected"],
                f"{b[str(a['selected'])]['roc_auc']:.6f}" if b else "—",
                interval(b["selected_minus_final"], "roc_auc", signed=True) if b else "—",
            ]
        )
    return table(
        [
            "Cell",
            *(f"A at {s}" for s in STEPS),
            "Chosen",
            "Filtered choice",
            "Selected B",
            "B selected − final [95% CI]",
        ],
        rows,
    )


def measure_rows(records):
    """Include all registered states and the randomization reference for each."""
    rows, correlations = [], []
    for r in records:
        for s in STEPS:
            b = r["assessment"][str(s)]
            draws = b["permuted_auc"]
            ci = b["bootstrap"]
            rows.append(
                [
                    r["cell"],
                    s,
                    interval(ci["roc_auc"], "roc_auc"),
                    f"{draws['mean']:.5f} [{draws['range95'][0]:.5f}, {draws['range95'][1]:.5f}]",
                    interval(ci["nll"], "nll"),
                    f"{b['delta_nll_half']:+.6f}",
                    f"{b['brier']:.6f}",
                ]
            )
            correlations.append(
                [
                    r["cell"],
                    s,
                    interval(ci["accuracy"], "accuracy"),
                    f"{b['class_one_fraction']:.4f}",
                    f"{b['log_odds_sd']:.6f}",
                    *(
                        f"{b[k]:+.4f}" if b[k] is not None else "undefined"
                        for k in ("mass_spearman", "initial_spearman")
                    ),
                ]
            )
    return "\n\n".join(
        [
            table(
                [
                    "Cell",
                    "Step",
                    "B AUC [95% CI]",
                    "Permuted labels, mean [central 95%]",
                    "NLL [95% CI]",
                    "NLL − ln 2",
                    "Brier",
                ],
                rows,
            ),
            table(
                [
                    "Cell",
                    "Step",
                    "B accuracy [95% CI]",
                    "Fraction called top",
                    "SD log odds",
                    "ρ mass",
                    "ρ initialization",
                ],
                correlations,
            ),
        ]
    )


def design(c):
    """Distinguish model selection, independent row filtering and inference targets."""
    m = c["inputs"]
    return (
        f"Panel A contains the first {SIZE:,} original validation jets. Its filtered sensitivity "
        f"keeps {m['selection_retained']:,}. Panel B consists of the next {SIZE:,} eligible jets "
        f"through original zero-based index {m['assessment_last_index']:,}. A rounded four-momentum "
        "match with training or any earlier validation row disqualifies a jet from B. Underlying "
        "events could still be shared. This is a new analysis of an existing development split."
    )


def historical(d):
    """Retain the original screen and both original validation scores beside reruns."""
    records = d["controls"]["records"]
    old = d["screen"]["untrained"]
    scores = d["logs"]["C1a"]["validation"]
    prev = {int(r[0].strip("`").split("=")[1]): [float(x.strip("`")) for x in r[1:]] for r in old}
    rows = []
    for r in records:
        seed, _ = cohort(r)
        a = r["selection"]
        rows.append(
            [
                r["cell"],
                seed,
                *(f"{v:.5f}" for v in prev[seed]),
                f"{a['prefix_auc']:.5f}",
                f"{a['prefix_log_odds_sd']:.5f}",
            ]
        )
    first = next((r for r in records if r["cell"] == 1), None)
    comparison = ""
    if first:
        pairs = [
            f"step {e['step']:,} from {e['val_roc_auc']:.6f} to {first['selection']['states'][str(e['step'])]['roc_auc']:.6f}"
            for e in scores
        ]
        comparison = (
            "For the shared cell, original and repeated panel A AUCs compare at "
            + " and ".join(pairs)
            + ". The rerun uses the corrected training source. "
            "No original row trace or untrained state is available to identify a cause of any difference."
        )
    return "\n\n".join(
        [
            "The historical initialization screen reports 1,024 validation jets with unknown row IDs. The new comparison uses the first 1,024. Old values are a [historical transcription](../../results/_screening.json). Compare at the displayed precision. Exact historical batching and the SD convention are unverified. Here SD uses the population denominator and log odds are the two logits’ difference.",
            table(["Cell", "Seed", "Old AUC", "Old SD", "New AUC", "New SD"], rows),
            comparison,
        ]
    )


def assignments(records):
    """Expose any incidental agreement with the real training labels and consumed sample."""
    rows = []
    for r in records:
        for group, m in r["trace"].items():
            rows.append(
                [
                    r["cell"],
                    group,
                    f"{m['n']:,}",
                    f"{m['true_positive_count']:,}",
                    f"{m['assigned_positive_count']:,}",
                    f"{m['agreement']:.6f}",
                    f"{m['correlation']:+.6f}",
                ]
            )
    return table(
        ["Cell", "Rows", "Count", "Original top", "Assigned top", "Agreement", "Pearson r"], rows
    )


def interpretation(c):
    """Read signs and scales from the complete fixed-endpoint series, including failures."""
    scored = finished(c)
    if not scored:
        return "B has no recorded outcome. No inference about recurrence is available."
    eps = [endpoint(r) for r in scored]
    ds = [m["delta_nll_half"] for m in eps]
    sd = [m["log_odds_sd"] for m in eps]
    clean_switches = sum(
        r["selection"]["selected"] != r["selection"]["filtered_selected"] for r in scored
    )
    return (
        f"Of {len(eps)} fixed endpoints, {sum(m['roc_auc'] < BAND[0] for m in eps)} fell below the AUC band and "
        f"{sum(m['roc_auc'] > BAND[1] for m in eps)} above it. Relative to predicting one half, "
        f"log loss changed by {min(ds):+.6f} to {max(ds):+.6f} nats per jet. "
        f"Log-odds SD ranged from {min(sd):.6f} to {max(sd):.6f}. "
        f"Excluding overlaps and repeats from A switched {clean_switches}/{len(scored)} checkpoint decisions. "
        "Ranks measure ordering even for almost constant probabilities. Neither an AUC difference nor a rank "
        "correlation establishes a causal mechanism or proves leakage absent."
    )


def reference_losses(done):
    """Separate the fixed half-probability benchmark from a descriptive in-panel optimum."""
    counts = {r["assessment_positive"] for r in done}
    if len(counts) != 1 or not 0 < min(counts) < SIZE:
        raise ValueError("The fixed B panel must have the same two class counts in every fit")
    n = counts.pop()
    p = n / SIZE
    h = -p * np.log(p) - (1 - p) * np.log1p(-p)
    loss = p * (1 - p)
    first, rows = endpoint(done[0]), []
    for r in done:
        e = endpoint(r)
        rows.append([
            r["cell"], f"{e['roc_auc']:.6f}", f"{e['class_one_fraction']:.6f}",
            f"{e['delta_nll_half']:+.7f}", f"{e['nll'] - h:+.7f}",
            f"{e['brier'] - 0.25:+.7f}", f"{e['brier'] - loss:+.7f}",
        ])
    return "\n\n".join([
        "### Why can a ranking below chance have lower log loss?",
        f"This is a **post hoc arithmetic check**. Panel B contains {n:,} positives among {SIZE:,} jets. "
        f"The fraction $q={n}/{SIZE}={p:.7f}$ minimizes empirical loss among constant predictions on B. "
        "For a constant probability $p$, the mean log loss is $-q\\log p-(1-q)\\log(1-p)$ "
        "and the Brier score is $q(1-q)+(p-q)^2$. Substituting $p=q$ gives "
        f"{h:.7f} nats and {loss:.7f}. This reference uses B labels and is unavailable for "
        "prediction on unseen data. It entered neither training nor checkpoint selection. "
        "[Proper scoring rules](https://doi.org/10.1198/016214506000001437) "
        "([Gneiting and Raftery](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf))",
        f"For example, the shared first fit at step {int(LAST):,} has AUC {first['roc_auc']:.6f}, "
        f"mean log loss {first['nll']:.7f} and predicts class one for "
        f"{first['class_one_fraction']:.2%} of jets. Changing the reference alters the size or "
        "sign of the score difference. Predicting one class for every jet fixes accuracy in a bootstrap "
        "that holds class counts fixed, even when the probabilities and ranks vary.",
        "All differences below subtract the indicated constant from the fixed endpoint on B. "
        "Lower loss is better. The positive prediction fraction uses the zero log-odds threshold.",
        table([
            "Cell", "AUC", "Predicted positive", "ΔNLL vs ½", "ΔNLL vs q",
            "ΔBrier vs ½", "ΔBrier vs q",
        ], rows),
    ])


def report(d):
    c = d["controls"]
    records, done = c["records"], finished(c)
    cfg = d["runs"]["C1a"]["config"]
    t, o = cfg["training"], cfg["optimizer"]
    old = d["runs"]["C1a"]["full"]["roc_auc"]
    parts = [
        "# Can shuffled training labels leave nonrandom rankings?",
        "[Frozen follow-up protocol](validation-control-protocol.md) · [Original review](independent-review.md) · [Ordered inputs and scores](../../results/controls/README.md) · [Code](../../scripts/validation_control.py) · [Reproduction](../../docs/reproducibility.md#reproduce-the-shuffled-training-label-diagnostic)",
        f"**Motivation.** C1a failed its prespecified test AUC band at {old:.6f}. The direction of that result was known before this follow-up. Permuting training labels leaves the relationship between evaluation features and their true labels intact. Even an untrained scoring rule can produce above- or below-chance rankings. A uniform permutation of evaluation labels at fixed scores has mean AUC one half. [Derivation](../../paper/main.tex) · [Original record](../experiments/t1_c1a_top_shuffled_s42/experiment.md)",
        "## Findings",
        summary(c),
        interpretation(c),
        "The [restricted label permutations](control-ranking.md) ask how much of the pooled ranking "
        "persists on average when the class frequencies in mass and multiplicity bins are preserved.",
        progress(c),
        "## Fixed design",
        design(c),
        f"Follow the [C1a recipe](../../configs/t1_c1a_top.yaml) on simulated [Top jets](https://zenodo.org/records/2603256). Use the coupled global-token network and smooth pair bias. No dropout. Preserve the split Muon rate {o['lr']:g}, auxiliary AdamW rate {o['adamw_lr']:g} and respective decay coefficients {o['weight_decay']:g} and {o['adamw_wd']:g}. Use {t['grad_accum_steps']} microbatches of {t['batch_size']} per update, clip the gradient norm at {t['grad_clip_norm']:g}, warm up for {t['warmup_steps']} updates, then decay by cosine. The only objective is binary classification by two-logit cross-entropy against the full permutation of training labels. Preserve repetitions in training. Each setting follows the earlier recipe to isolate the assignment, initialization and sampling interventions. No hyperparameters are tuned in this follow-up.",
        f"Evaluate the initialization but disallow its selection. The higher AUC on A at {STEPS[1]:,} or {STEPS[2]:,} updates selects the checkpoint, with an earlier tie break. Retain all states before computing B. **Primary outcome** is the latter fixed step on B, regardless of the choice on A. No temperature is fitted. The constant 0.5 predictor has AUC 0.5, log loss ln 2 and Brier loss 0.25 by definition.",
        matrix(c, "../"),
    ]
    if records:
        parts.extend(
            [
                "## Did the labels change as intended?",
                "Each training batch is checked against an independently indexed permutation before transfer to the optimizer. The trainable model sees only the four-vectors, type indicators and masks. The [tensor buffer copy](../../src/collider_ml/training/cuda_graphs.py) supplies targets to the cross-entropy calculation separately. Coincidental agreement is expected for binary targets. The original targets are used for these diagnostics, never as the loss target array. The repeated training seed requires identical initial tensors and an identical sequence of consumed rows.",
                assignments(records),
                "## Did validation selection matter?",
                decision_rows(records),
                "Filtered choice reapplies the same decision to retained A rows. The selected-minus-final interval holds the original A decision fixed and resamples B jointly. Reusing the final state gives exactly zero difference by construction.",
                "## Comparison to earlier observations",
                historical(d),
            ]
        )
    if done:
        parts.extend(
            [
                "## All assessment outcomes",
                "![Conditional B intervals, initialization and fixed follow-up endpoints](../../assets/figures/validation_controls.png)",
                f"Intervals use {REPEATS:,} stratified paired percentile resamples of B jets. The distinct central reference range uses {REPEATS:,} uniform label permutations on each fixed score vector, retaining class counts and sharing permutations across states. Neither quantifies variation over training runs. Correlations are Spearman coefficients against capped jet mass and against the same initialization’s scores. No p-values, adjusted significance tests or population-level claim are made. [Definitions and sources](../standardized-methods-review.md) · [Implementation](../../src/collider_ml/evaluation/controls.py)",
                measure_rows(done),
                reference_losses(done),
                *replay_details(c),
            ]
        )
    if records:
        parts.extend(
            [
                "## Resource observations",
                f"Local {records[0]['training']['hardware']['gpu_name']}. No cloud cost. Fit wall time includes data preparation, checkpointing and the initial-state A replay. The training timer excludes setup and initial graph capture. The assessment timer includes uncertainty calculation. Peak allocation is the PyTorch high-water mark. Reservation, host RAM maxima and mean system CPU are sampled. Power and energy cost were not measured for each fit. A start step of zero means the fit was launched from initialization.",
                resources(records),
                f"[Tensor states and examples]({HUB}{MODEL}) · [Model collection]({COLLECTION})",
            ]
        )
    parts.extend(
        [
            "## Threats to inference",
            "This is a fixed, short, one-dataset follow-up prompted by an anomalous control. The two slices share one cell. The training seed changes both model initialization and batch order. There is no full factorial interaction estimate. Panel B is outside this selection decision, within a previously used validation split. Jet fingerprints cannot establish event independence. Conditional uncertainty can understate variation when related events remain. Recurrence would refute a general guarantee of chance ranking under this intervention. It could not prove the absence of leakage or explain the original score uniquely. The architecture hypotheses still require fresh, controlled comparisons.",
        ]
    )
    return "\n\n".join(parts)


def example_rows(r, key):
    """Report one set of row identities at all three steps, including the initial state."""
    ex = r[key]
    return table(
        [
            "Validation row",
            "True label",
            "Particles",
            "Mass (GeV)",
            *(f"P(top) at {s}" for s in STEPS),
        ],
        [
            [
                a["index"],
                a["true_name"],
                a["multiplicity"],
                f"{a['jet_mass']:.2f}",
                *(f"{ex[str(s)][j]['probabilities'][1]:.5f}" for s in STEPS),
            ]
            for j, a in enumerate(ex["0"])
        ],
    )


def experiment(r):
    seed, perm = cohort(r)
    i = r["cell"]
    a = r["selection"]
    folder = REPORTS / "experiments" / r["run_id"]
    links = (
        f"[Original settings](../../../configs/t1_c1a_top.yaml) · [Raw record](../../../results/controls/{r['run_id']}.json) "
        f"· [Protocol](../../reviews/validation-control-protocol.md) · [All trajectories](../../reviews/validation-controls.md) "
        f"· [Tensor states]({HUB}{MODEL}/tree/main/{r['run_id']})"
    )
    purpose = (
        "Revisit the original seed pair under the corrected training code. The historical trajectory lacks a complete training trace."
        if i == 1
        else "Change the shuffled training targets alone relative to cell 1. Check that the initial weights and consumed input order match."
        if seed == CELLS[0][0]
        else "Use the target assignment from cell 1 and change the training seed. Initialization and optimizer input order vary together."
    )
    result = (
        f"Panel A chose step {a['selected']:,}. Repeating selection after filtering A chose step {a['filtered_selected']:,}. "
        "Only the original choice supplies the selected checkpoint."
    )
    sections = [
        f"# Shuffled training labels · cell {i}",
        links + " · [Learnings](learnings.md)",
        purpose,
        f"Training seed {seed}, permutation seed {perm}. The original C1a horizon, optimizer, cross-entropy objective and Top inputs are fixed for comparison. No hyperparameter search. The [methods](../../standardized-methods-review.md) distinguish label shuffling during fitting and evaluation. The [reproduction guide](../../../docs/reproducibility.md#reproduce-the-shuffled-training-label-diagnostic) describes the two commands.",
        result,
        decision_rows([r]),
        assignments([r]),
        resources([r]),
        "### Example predictions on the first panel A jets",
        example_rows(r, "selection_examples"),
    ]
    if "assessment" in r:
        m = endpoint(r)
        band = "outside" if outside(m["roc_auc"]) else "inside"
        delta = r["assessment"]["selected_minus_final"]["estimate"]
        result += (
            f" B AUC at the fixed endpoint was {m['roc_auc']:.6f}, {band} the original descriptive band. "
            f"The A-selected minus fixed AUC difference on B was {delta:+.6f}. "
            f"Raw log loss changed by {m['delta_nll_half']:+.6f} nats relative to a constant half."
        )
        sections.extend(
            [
                "### Assessment outside selection",
                "The intervals resample B jets at fixed weights and selection. Label permutations hold the scores fixed. ρ denotes Spearman correlation. All examples use the first eligible rows in order.",
                measure_rows([r]),
                example_rows(r, "assessment_examples"),
            ]
        )
    else:
        result += " Assessment on B remains pending."
    write(folder / "experiment.md", "\n\n".join(sections))
    write(
        folder / "learnings.md",
        f"# What cell {i} can tell us\n\n{purpose}\n\n{result}\n\nAUC depends on order and can change sharply even with nearly constant predictions. Use the other trajectories, the raw loss and the rank correlations to interpret it. A single cell is insufficient to explain C1a or validate the architecture. [Experiment](experiment.md) · {links}",
    )


def card(c):
    """One Hub model repository contains all frozen states of these negative controls."""
    home = REPO + "/blob/main/"
    rows = []
    for r in c["records"]:
        key = "assessment_examples" if "assessment" in r else "selection_examples"
        samples = r[key]
        first = samples["0"][0]
        rows.append(
            [
                f"[{r['cell']}]({HUB}{MODEL}/tree/main/{r['run_id']})",
                *cohort(r),
                "B" if "assessment" in r else "A",
                first["index"],
                first["true_name"],
                *(f"{samples[str(s)][0]['probabilities'][1]:.5f}" for s in STEPS),
                f"{endpoint(r)['roc_auc']:.6f}" if "assessment" in r else "pending",
            ]
        )
    return f"""---
library_name: pytorch
tags:
- collider-physics
- negative-control
- jet-tagging
---

# Validation-only shuffled-label models

These deliberately corrupted training assignments are for studying evaluation methodology. They are unsuitable for scientific tagging or deployment. Author of the study is Libor “Burny” Burian, Hypercurious Lab.

{summary(c)}

{design(c)}

{replay_summary(c)}

Use the [protocol]({home}reports/reviews/validation-control-protocol.md), [results and intervals]({home}reports/reviews/validation-controls.md), [data and evidence guide]({home}results/controls/README.md) and [code]({home}src/collider_ml/training/control_fit.py). The starting and fitted tensor states use a local coupled L-GATr-slim classifier on simulated [Top jets](https://zenodo.org/records/2603256) with no extra particle identifiers. [Architecture and precision caveats]({home}docs/architecture.md) · [Original study]({COLLECTION})

## Example raw top probabilities

Each row shows the first eligible jet on the indicated validation panel. The A panel supplies examples only until B is available. The B AUC column uses all its jets at the final fixed step.

{table(["Cell", "Training seed", "Permutation seed", "Panel", "Row", "Truth", *(f"P(top) at {s}" for s in STEPS), "B AUC"], rows)}

## Loading a tensor state

Use the [locked environment]({home}docs/reproducibility.md). Each subdirectory includes the configuration, full measurement record, example predictions and tensor-only states. The CPU example below loads the first available cell and checks the chosen weight file. Choose an immutable Hub revision for archival work. The training scripts expect the data paths and the original source files described in the linked guide.

```python
import json
import logging
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download
from collider_ml.evaluation.evidence import digest
from collider_ml.pipeline import build_model_phase
from collider_ml.release import release_inputs

repo = "{MODEL}"
folder = "{c["records"][0]["run_id"]}"
record = json.loads(Path(hf_hub_download(repo, folder + "/record.json")).read_bytes())
cfg = record["config"]
spec, collate = release_inputs(cfg)
model = build_model_phase(cfg, spec, {{}}, logging.getLogger("control"))
step = "{LAST}"
path = Path(hf_hub_download(repo, f"{{folder}}/step-{{step}}.pt"))
assert digest(path) == record["weights_sha256"][step]
model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
model.eval()
```

The saved scores use the fixed GPU batching. No calibration or test fine-tuning is performed. A fresh CPU forward pass can differ by roundoff. For the class-one probability apply a softmax over the two logits and take column one.

The [fixed-score analysis]({REPO}/blob/main/reports/reviews/control-ranking.md) compares pooled validation AUC with its expected value when evaluation labels are reassigned only among jets of similar mass and multiplicity. This is a separate descriptive analysis of the same predictions.
"""


def render(d):
    """Publish only completed observations. Keep the full schedule accessible from the outset."""
    c = d["controls"]
    write(REPORTS / "reviews" / "validation-controls.md", report(d))
    for rec in c["records"]:
        experiment(rec)
    if c["records"]:
        write(REPORTS / "model-cards" / "validation-controls.md", card(c))
