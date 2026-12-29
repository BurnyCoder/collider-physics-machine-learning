"""Write interpretable summaries and per-experiment evidence, retaining historical links."""

import math
from pathlib import Path

import yaml

from . import (
    ablations,
    attribution,
    early_comparisons,
    early_reports,
    exposure,
    head_to_head,
    overlap_report,
    paired_readouts,
    precision,
    probes,
    qg_reports,
    rank_report,
    replay,
    resource_report,
    sensitivity,
    source_report,
    trajectories,
    verification,
)
from . import control_reports as controls
from . import readme_diagnostics as diag
from . import tables as t
from .control_check import replay_summary
from .data import DATASETS, HUB, OLD, PAUSED, ROOT, read, update, write

REPORTS = ROOT / "reports"
EXPERIMENTS = REPORTS / "experiments"
NOTES = {
    "M2v3": (
        "Compare a joint vector–scalar GLU and smooth rest-frame pair bias with two regularized slim baselines.",
        "The selected checkpoint has lower raw NLL and higher AUC than B1 and B2. In the original paired analysis the full-sample intervals for both rejection measures against either control include zero. With more draws the R50 bounds against B2 are positive on both panels. R30 and both rejection comparisons with B1 remain inconclusive. Combined changes, a mid-pass reshuffle absent from both baselines, post hoc selection and one seed limit attribution.",
        "Use one-change-at-a-time ablations of the two coupling paths and the bias, crossed with the regularization recipe. Hold both compute and update budgets in view.",
    ),
    "B2": (
        "Increase hidden scalar width to approximate the total parameter count of the coupled model. Keep the optimizer recipe, training horizon and input features fixed.",
        "Additional width did not match the observed AUC of M2v3 here. Similar parameter count leaves representation, optimization geometry, throughput and tuning effort unmatched. This does not exclude capacity as a general explanation.",
        "Repeat with paired initializations where possible, a fixed tuning budget, and independent training seeds. Include a compute-matched control.",
    ),
    "B1": (
        "Test the upstream slim backbone under the same local optimizer and regularization recipe as M2v3.",
        "This is a recipe-matched baseline. It had fewer parameters and less elapsed training time. Its architecture and preprocessing differ from a reproduction of the published paper's complete pipeline.",
        "Measure the published training recipe separately and run the paired architecture ablations. The full-sample rejection comparisons remain inconclusive.",
    ),
    "M2v2": (
        "Train the joint-normalization and global-token variant chosen from short validation screens, using hard floors on pair features.",
        "The final logged validation loss was higher than earlier values. The stored best checkpoint precedes the last saved state. Interpreting this as proof of memorization, or attributing later gains solely to a pair-feature floor, would require new controls.",
        "Cross hard and smooth floors with dropout and weight decay while holding the cosine horizon fixed. Reproduce the interrupted trajectory separately from a fresh run.",
    ),
    "C2": (
        "Provide a fast set-based comparison using a per-particle network, masked sum and jet-level network on detector features.",
        "This local implementation had lower test accuracy and AUC and higher log loss than B1 and B2. Architecture size, data representation, optimizer and update budget all differ. This is neither a lower bound nor an exact reproduction of the published PFN.",
        "Compare tuned PFN recipes with identical input information and sample budgets. A mass window changes the task and cannot establish the use of substructure by itself.",
    ),
    "C1a": (
        "Permute the training targets while keeping validation and test labels intact. Chance associations can remain.",
        "Failed the registered AUC band. Tiny variation in nearly constant probabilities can carry ranking information. Validation-based selection can favor a positive sign. The data do not identify a unique cause or establish freedom from leakage.",
        "Compare fixed endpoints with validation-selected ones across independent permutations. Log untrained outputs on the same inputs and retain all trajectories.",
    ),
    "C1b": (
        "Break the correspondence between whole jets and test labels while preserving each jet internally. Validation remains unpermuted.",
        "Passed the AUC band but made confident mistakes and had much higher log loss. The original mass and train-exclusion fields used the wrong input order. The corrected statistics are permutation diagnostics only.",
        "Require a source index for every shuffled input. Keep the diagnostic separate from physical background measurements and from ordinary matched-jet comparisons.",
    ),
    "M4a": (
        "Apply the M2v3 recipe to a distinct classification task by training new weights with particle identities and charge.",
        "The model separates simulated light quark and gluon jets on the local file split. B5a stopped before its final test evaluation. Cross-paper differences and a separate training run do not measure transfer or an architectural gain.",
        "Check the separate same-width comparison, repeat across seeds on untouched events and verify label, flavor and particle-ID mappings before comparing other publications.",
    ),
}


def progress(d):
    """Count evaluated artifacts separately from independently fitted checkpoints."""
    rows = d["runs"]
    top = sum(r["dataset"] == "top" for r in rows.values())
    releases = sum(r["weights"] is not None for r in rows.values())
    return (
        f"**Original study** · **{len(rows)} test evaluations** ({top} Top, {len(rows) - top} QG), **{releases} released checkpoints**, "
        f"and **{len(PAUSED)} paused fits**. C1b reuses a model. The observed benchmark training seed is "
        f"{rows['M2v3']['seed']}. No registered multi-seed test is complete. The original queue is paused."
    )


def headline(d, prefix="reports/reviews/"):
    """State the paired estimand and its conditional interpretation beside the results."""
    r, b = d["runs"]["M2v3"], d["runs"]["B2"]
    return (
        f"Across {r['full_n']:,} Top test jets, M2v3 scored **{r['full']['accuracy']:.3%}** accuracy "
        f"and **{r['full']['roc_auc']:.6f}** AUC, versus **{b['full']['accuracy']:.3%}** and "
        f"**{b['full']['roc_auc']:.6f}** for B2. M2v3 took {r['seconds'] / 3600:.2f} recorded training hours "
        f"compared with {b['seconds'] / 3600:.2f} for B2. The following differences use the same test rows for both models. "
        f"Brackets give 95% percentile intervals over {r['replicates']:,} class-stratified paired bootstrap "
        f"draws. They condition on these checkpoints and temperatures.\n\n"
    ) + t.paired(d, compact=True) + (
        f"\n\n**How much does the simulation matter?** {precision.headline(d)} "
        "R30 against B2 and both rejection intervals against B1 still span zero. "
        f"[Endpoint precision]({prefix}precision.md)"
    )


def control(d):
    """Preserve the preregistered failure even if additional diagnostics are collected."""
    a, b = d["runs"]["C1a"], d["runs"]["C1b"]
    val = d["logs"]["C1a"]["validation"]
    return (
        f"**C1a failed** the registered 0.49–0.51 AUC band with "
        f"{t.interval(a['full_intervals']['roc_auc'], 'roc_auc')}. The training-label permutation had "
        f"correlation {d['splits']['top']['shuffle_train']['correlation']:.6f} with the original labels. "
        f"Clean validation-prefix AUC moved from {val[0]['val_roc_auc']:.6f} to {val[-1]['val_roc_auc']:.6f}, "
        f"and the higher value selected the checkpoint. Raw top probabilities spanned "
        f"{a['range_p1'][0]:.5f}–{a['range_p1'][1]:.5f}. NLL was {a['full']['nll']:.6f} "
        f"versus {math.log(2):.6f} for a constant half-probability. "
        f"**C1b passed** with {t.interval(b['full_intervals']['roc_auc'], 'roc_auc')}. "
        "Neither control can certify absence of leakage."
    )


def checks(d):
    e = d["splits"]["top"]["rounded"]
    r = d["runs"]["M2v3"]
    return (
        f"- **Repeated jets.** {e['train_val']:,} validation rows matched training. "
        f"{e['train_test']:,} test rows matched training and {e['val_test']:,} matched validation. "
        f"Removing either kind of test overlap and keeping one copy per remaining input left "
        f"{r['filtered_n']:,} jets. The AUC and log-loss differences persist. In the original "
        f"{r['replicates']:,} draws the R50 interval against B2 touched zero on the full sample "
        "and excluded zero after filtering. See the [larger simulation](reports/reviews/precision.md) "
        "for uncertainty in these bounds. Filtering cannot undo development on overlapping data. "
        "[Source audit](results/_split_audit.json)\n"
        f"- {control(d)} [Controls and calibration](reports/experiments/t1_c1a_top_shuffled_s42/experiment.md)\n"
        "- **Boosts and probes.** M2v3 had smaller mean relative logit error at γ = 5 than B2, B1 "
        "and M2v2 but still exceeded the registered FP32 tolerance. Compared with B2, a linear model "
        "recovered mass and approximate τ₃ better from M2v3 and particle count worse. "
        "[Per-run diagnostics](reports/experiments/t1_m2_c3_top_muon_reg_s42/experiment.md)"
    )


def links(d, prefix=""):
    return " · ".join(f"[{key}]({prefix}{r['id']}/experiment.md)" for key, r in d["runs"].items())


def fit_description(key, r, logs):
    """Record the actual selection and distinguish elapsed time from a compute match."""
    if key == "C1b":
        return f"Evaluation only. Reused the M2v2 checkpoint at step {r['best_step']:,}. The test permutation seed was {r['config']['data']['control_seed']}."
    c = r["config"]
    step = c["training"]
    opt = c["optimizer"]
    companion = (
        f" with auxiliary AdamW at {opt['adamw_lr']:g}, decay {opt['adamw_wd']:g}"
        if opt["name"] == "muon"
        else ""
    )
    m = c["model"]
    architecture = (
        f"Per-particle widths {m['phi_sizes']} and readout widths {m['f_sizes']}."
        if key == "C2"
        else f"{m['num_blocks']} blocks, {m['num_heads']} heads, {m['hidden_v_channels']} vector and "
        f"{m['hidden_s_channels']} scalar channels, dropout {m.get('dropout_prob') or 0:g}."
    )
    return (
        f"{architecture} {r['params']:,} parameters, {r['trainable']:,} trainable. "
        f"FP32 cross-entropy training with seed {r['seed']}, "
        f"{'SplitBlockMuon' if opt['name'] == 'muon' else 'AdamW'} at {opt['lr']:g}, "
        f"decay {opt['weight_decay']:g}{companion}. "
        f"Microbatch {step['batch_size']} × {step['grad_accum_steps']} accumulated batches. "
        f"Linear warmup over {step['warmup_steps']:,} updates, cosine schedule planned for "
        f"{step['max_steps']:,} steps. Validate every {step['val_interval_steps']:,} steps on the first "
        f"{r['prefix']:,} validation jets. The highest logged validation AUC selected step "
        f"{r['best_step']:,}. The last saved step is {logs['latest_step']:,}. "
        f"The selected checkpoint scored {r['validation']['roc_auc']:.6f} AUC on full validation. "
        f"Recorded training time {r['seconds']:.2f} s, highest logged PyTorch peak allocation "
        f"{logs['peak_allocated_gib']:.3f} GiB. The allocation counter excludes reserved but unused memory."
    )


def experiment(d, key, r, config):
    """One traceable record for each run. Historical interpretations are linked separately."""
    purpose, finding, follow = NOTES[key]
    folder = EXPERIMENTS / r["id"]
    origin = f"{OLD}/reports/experiments/{r['id']}"
    hub = (
        f" · [Pinned weights]({HUB}{r['weights']['repo']}/tree/{r['weights']['revision']})"
        if r["weights"]
        else ""
    )
    sections = [
        f"# {key} · {r['label']} on {DATASETS[r['dataset']]}",
        f"[Configuration](../../../configs/{config}) · [Original record](../../../results/{r['id']}.json) "
        f"· [Replay](../../../results/_score_audit.json) · [Telemetry](../../../results/_provenance.json){hub}",
        f"## Question and status\n\n{purpose}\n\n{finding} "
        "[Registered hypotheses](../../preregistration.md) · [Post hoc assessment](../../reviews/independent-review.md)",
        "## Implementation\n\n" + fit_description(key, r, d["logs"].get(key)),
        "## Observed test scores",
        f"Full sample {r['full_n']:,} jets. Filtered sample {r['filtered_n']:,} jets. "
        f"Intervals use {r['replicates']:,} class-stratified resamples of jets with checkpoint and "
        "calibration fixed. Exclude train removes inputs found in training. Filtered additionally excludes "
        "validation matches and later copies within test, then uses a temperature fitted on unique "
        "validation rows outside training. A dash denotes an unavailable or inapplicable statistic. "
        "[Metric definitions](../../standardized-methods-review.md) · [Masks](../../../results/_split_audit.json)",
        t.single(r),
    ]
    if key in d["pairs"] or key == "M2v3":
        group = d if key == "M2v3" else {"pairs": {key: d["pairs"][key]}}
        sections.extend(
            [
                "## Observed differences with paired 95% intervals",
                t.paired(group),
                "Subtraction is always M2v3 minus the named comparator. Smaller log losses and larger classification metrics favor M2v3. No adjustment for repeated model development or multiple endpoints.",
            ]
        )
    mass = r["mass"]
    if key == "C1a":
        sections.extend(
            [
                "## Control check",
                control(d),
                f"Log-odds SD {r['test_log_odds_sd']:.6f}. A strictly increasing rescaling preserves ranks. "
                f"Validation-fitted T = {r['full']['val_temperature']:.6f} expands these small residual scores. "
                "The old initialization screen below used a different, smaller validation subset. "
                "Its logits are missing. It cannot provide a causal explanation for this run. "
                "[Transcription](../../../results/_screening.json)",
                t.table(
                    ["Historical initialization", "Validation AUC", "Log-odds SD"],
                    d["screen"]["untrained"],
                ),
            ]
        )
    if key == "C1b":
        sections.extend(
            [
                "## Permutation alignment",
                control(d),
                f"Correlation with the permuted source log odds is {r['source_log_odds_correlation']:.10f}. "
                f"Using the actual input row for mass gives dCor {mass['qcd_dcorr']:.6f} "
                f"and JSD {mass['qcd_jsd_eps50']:.6f} in the target-zero group. This group mixes "
                "physical classes. Ignore the old JSON fields `mass_sculpting` and `test_metrics_dedup`. "
                "Use `mass` and `corrected_train_exclusion` in the replay instead.",
            ]
        )
    else:
        lo, hi = mass["mass_window_gev"]
        sections.extend(
            [
                "## Dependence on reconstructed mass",
                f"On a background subsample the distance correlation of mass with raw signal probability is "
                f"{mass['qcd_dcorr']:.5f} ± {mass['qcd_dcorr_se']:.5f} (block jackknife SE). "
                f"The base-2 Jensen–Shannon divergence is {mass['qcd_jsd_eps50']:.5f}. "
                f"The signal-median cut accepts {mass['qcd_pass_count_eps50']:,} background jets before "
                "[histogram limits](../../reviews/score-conventions.md#which-jets-enter-the-mass-histograms) are applied. "
                f"Restricting to [{lo:g}, {hi:g}] GeV retains {mass['mass_window_n_jets']:,} jets. "
                f"Within that range R50 is {mass['mass_window_r50']:.2f} and R30 is {mass['mass_window_r30']:.2f}. "
                "These diagnostics cannot establish decorrelation, independence or physical discovery sensitivity.",
            ]
        )
    if r["probes"]:
        sections.extend(
            [
                "## Archived linear probes",
                t.probe_table(r),
                "The readouts used validation features for standardization, ridge penalty selection and fitting. "
                "They were then scored on test prefixes. "
                "The τ targets use approximate axes. A duplicate scalar column can arise from the same pooled representation. "
                "[Probe implementation](../../../src/collider_ml/evaluation/diagnostics.py)",
            ]
        )
    if r["boost"]:
        sections.extend(
            [
                "## Archived boost stress test",
                t.boosts(r),
                "Relative error uses each logit, which can be close to zero. Absolute probability and log-odds differences "
                "are less sensitive to a common logit shift. A dash means the archive lacks the field. "
                "Fixed laboratory references change the physical relation to the beams. Repeated γ values reuse jets. "
                "[Implementation](../../../src/collider_ml/pipeline.py)",
            ]
        )
    if key in d["probe_check"]["records"]:
        sections += [
            "## Comparison with fixed and permuted-target readouts",
            f"[All definitions and intervals](../../reviews/probe-sensitivity.md#{key.lower()}) "
            f"· [Validation and test matrices](../../../results/probes/{key}.npz) "
            f"· [Predictions](../../../results/probes/{key}-predictions.npz)",
        ]
    if key == "M4a":
        sections.extend(["## Same-width baseline and external evaluation", qg_reports.linked(d["qg"], "../../reviews/")])
    if key in d["ablations"]["records"]:
        sections.extend([
            "## Fixed-weight interventions",
            ablations.finding(key, d["ablations"]["records"][key]),
            f"[Interpretation and controls](../../reviews/ablations.md) · "
            f"[All validation contrasts](../../../results/ablations/{key}.json)",
        ])
    if key in exposure.KEYS:
        sections.extend([
            "## Training exposure",
            "M2v3 restarted inside a pass. B1 and B2 ran continuously. The restart changed "
            "the sequence of permutations. The [checkpoint and training history check]"
            "(../../reviews/training-records.md) compares reconstructed visits through selection "
            "and all validation scores before and after the interruption.",
        ])
    sections += [
        "## Example outputs",
        t.table(
            [
                "Row",
                "Target",
                "Prediction",
                "Raw P(class 1)",
                "pT (GeV)",
                "Mass (GeV)",
                "N",
                "Shown",
            ],
            (
                [
                    s["index"],
                    s["true_name"],
                    s["pred_name"],
                    f"{s['probabilities'][1]:.4f}",
                    s["jet_pt"],
                    s["jet_mass"],
                    s["multiplicity"],
                    len(s["constituents"]),
                ]
                for s in r["samples"]
            ),
        ),
        "Class-balanced lowest indices. Scores are rounded. For C1b the target identifies the original row, not the source class.",
        f"[Learnings](learnings.md) · [Original report, superseded interpretation]({origin}/experiment.md)",
    ]
    write(folder / "experiment.md", "\n\n".join(sections))
    write(
        folder / "learnings.md",
        f"# {key} · Interpretation\n\n{finding}\n\n{follow}\n\n"
        f"[Scores, configuration and limitations](experiment.md) · [Methods](../../standardized-methods-review.md) "
        f"· [Historical notes]({origin}/learnings.md)",
    )


def screening(d):
    """Retain the reported ablations without promoting transcription to primary evidence."""
    records = d["screen"]
    folder = EXPERIMENTS / "t1_stage1_screening"
    old = f"{OLD}/reports/experiments/t1_stage1_screening"
    val = d["logs"]["M1"]["validation"]
    write(
        folder / "experiment.md",
        f"""# Stage 1 · Exploratory validation screens

[Transcribed rows](../../../results/_screening.json) · [Historical report]({old}/experiment.md) · [M1 telemetry](../../../results/_provenance.json) · [Design](../../preregistration.md)

These are the available early results. The labels below retain the original run shorthand. The individual screening predictions, complete configs, timing logs and uncertainty estimates are missing for most rows. Counts here describe table entries, with M1 appearing twice. They do not establish the number of independent training runs. The older report describes a short validation prefix, fixed seed, cosine training and changes in warmup between M1, the short probes and the upstream-style variant. Exact budget matching is unverified.

## Reported step 2,500 ablations

{t.table(["Arm", "Val loss", "Acc.", "AUC", "R50", "R30"], records["step_2500"])}

Removing the coupled gate worsened the early reported loss. Removing the pair bias reduced loss slightly but also lowered AUC and rejection. Removing class attention restored a global token throughout the model. That comparison changes how long the readout participates as well as how it pools.

## Reported step 5,000 comparisons

{t.table(["Arm", "Params", "Features", "Optimizer", "Val loss", "Acc.", "AUC", "R50", "R30", "ECE"], records["step_5000"])}

The lowest reported loss motivated M2v2. Rejection did not pick the same arm. Optimizer settings, warmup, symmetry references, normalization and pooling were not varied in a balanced factorial design. The evidence cannot demonstrate additive causal gains, final-horizon effects or formal falsification.

## M1 checkpoint trajectory

{t.table(["Step", "Val loss", "Acc.", "AUC", "R50", "R30"], ([row[k] for k in ("step", "val_loss", "val_accuracy", "val_roc_auc", "val_r50", "val_r30")] for row in val))}

The [original probe notes]({old}/experiment.md) include a small train/validation comparison, scalar and combined readouts for mass, multiplicity, transverse momentum, pseudorapidity and subjettiness, and an intervention on the reference tokens. No features or intervention arrays for those checks accompany the table. Readout widths differed. A negative pseudorapidity R² cannot establish frame suppression. A small train/validation gap cannot prove underfitting. See the [limitations](../../reviews/independent-review.md).""",
    )
    write(
        folder / "learnings.md",
        f"""# What the validation screens can tell us

The [tables](experiment.md) favor joint normalization and the global-token version at these short horizons. The selected recipe changed after the screen. The ranking of validation loss differs from the ranking of tail rejection. The effects of learning rate, normalization and pooling remain confounded. Preserve every arm and evaluate one change at a time with a fixed budget and paired seeds before adjudicating [H1–H4](../../preregistration.md).

[Historical notes]({old}/learnings.md) · [Source tables](../../../results/_screening.json)""",
    )


def partial_top(prefix="", *, root=False):
    """Report only the observed endpoints. A training row is not a validation decision."""
    snapshot = read("_partial_top")
    second = read("_partial_top_followup")
    results = "results" if root else prefix + "../results"
    reviews = "reports/reviews" if root else prefix + "reviews"
    if (second["recipe"] != snapshot["recipe"] or second["run_id"] == snapshot["run_id"]
            or second["validation"] or second["last_validation_step"] is not None
            or not 0 < second["last_training_step"] < yaml.safe_load(
                (ROOT / second["recipe"]).read_bytes())["training"]["val_interval_steps"]):
        raise ValueError("Recheck the separate A3-Reg attempt and its validation status")
    return (
        f"**Full-length ablations.** The [first A3-Reg trace]({results}/_partial_top.json) "
        f"ends at training step {snapshot['last_training_step']:,}. Its last logged validation "
        f"was at step {snapshot['last_validation_step']:,}. The separate attempt "
        f"[`{second['run_id']}`]({results}/_partial_top_followup.json) ends at training step "
        f"{second['last_training_step']:,} with no logged validation. A1-Reg has a "
        f"[protocol]({reviews}/full-ablation-plan.md) but no archived fit. "
        "No frozen test result exists for either ablation. The early factorial study is separate."
    )


def config_tables(d):
    """Make deferred variants visible even when the experiment was never run."""
    files, rows = {}, []
    ids = {x["id"]: key for key, x in d["runs"].items()}
    paused = {v: k for k, v in PAUSED.items()}
    snapshot = read("_partial_top")
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        run_id = cfg["run_id"]
        if run_id in files:
            raise ValueError(f"Duplicated config run ID {run_id}")
        files[run_id] = path.name
        m = cfg["model"]
        opt = cfg.get("optimizer", {})
        train = cfg.get("training", {})
        status = "Deferred"
        if run_id in ids:
            key = ids[run_id]
            if cfg != d["runs"][key]["config"]:
                raise ValueError(f"The archived recipe diverges from {path}")
            status = f"[{key}](experiments/{run_id}/experiment.md)"
        elif run_id in paused:
            status = paused[run_id] + " paused"
        elif run_id == snapshot["run_id"]:
            if not 0 < snapshot["last_validation_step"] <= snapshot["last_training_step"] < train["max_steps"]:
                raise ValueError("Check the partial Top trace against the configured horizon")
            status = f"[Partial log through {snapshot['last_training_step']:,}](../results/_partial_top.json)"
        elif run_id == "t1_a1_reg_no_coupled_glu_s42":
            status = "[Planned](reviews/full-ablation-plan.md)"
        elif cfg["dataset"] == "synthetic_top":
            status = "Smoke only"
        elif cfg.get("evaluation_source"):
            status = f"Deferred, reuse [{Path(cfg['evaluation_source']).stem}](../configs/{cfg['evaluation_source']})"
            opt = {}
        flags = [
            label
            for field, label in [
                ("use_coupled_glu", "coupling"),
                ("use_per_grade_norm", "per-grade"),
                ("use_class_attn", "class attention"),
                ("pair_smooth_floors", "offsets"),
                ("use_tta", "TTA"),
                ("use_equiv_adapter", "adapter"),
            ]
            if m.get(field)
        ]
        flags += [m.get("pair_bias_mode", "lund_rest")] if m.get("use_pair_bias") else []
        if m.get("hidden_s_channels"):
            flags += [f"{m['hidden_s_channels']} scalars"]
        if cfg.get("loss", {}).get("pauc_weight", 0):
            flags.append("tail loss")
        if cfg["data"].get("shuffle_labels"):
            flags.append("label shuffle")
        if cfg["data"].get("shuffle_test_features"):
            flags.append("test permutation")
        rows.append(
            [
                f"[`{path.stem}`](../configs/{path.name})",
                status,
                cfg["dataset"],
                m["type"],
                ", ".join(flags) or "—",
                cfg.get("seed", "—"),
                f"{opt['name']} {float(opt['lr']):g} / {float(opt.get('weight_decay', 0)):g}"
                if opt
                else "reuse",
                f"{train.get('batch_size', '—')} × {train.get('grad_accum_steps', 1)}"
                if opt
                else "—",
                train.get("max_steps", "—") if opt else "—",
                "AMP" if train.get("use_amp") else "FP32",
            ]
        )
    return files, t.table(
        [
            "Recipe",
            "Evidence",
            "Data",
            "Model",
            "Settings",
            "Seed",
            "Optimizer LR / decay",
            "Batch × accum.",
            "Planned steps",
            "Precision",
        ],
        rows,
    )


def summary(d):
    """Compact, linkable numerical evidence for the review, including known failures."""
    m, b, q, a, perm = [d["runs"][k] for k in ("M2v3", "B2", "M4a", "C1a", "C1b")]
    counts = d["splits"]["top"]["splits"]["test"]["class_counts"]
    g = m["boost"]["joint_spurions"]["gamma_5.0"]
    h = m["boost"]["fixed_lab_spurions"]["gamma_5.0"]
    raw = d["splits"]["top"]["rounded"]
    errors = d["runs"].values()
    return f"""# Results and verification

{progress(d)}

[Independent CPU checks](reviews/cpu-audit.md) · [Earlier review](reviews/independent-review.md) · [Score replay](../results/_score_audit.json) · [Inputs](../results/_split_audit.json) · [Training and releases](../results/_provenance.json) · [Methods](standardized-methods-review.md)

## Local results

{t.overview(d, "../")}

Open each report for the exact method, source links, full and filtered test scores, single-model intervals, training history and examples.

{links(d, "experiments/")}

## Observed differences with pointwise 95% intervals

{t.paired(d)}

Accuracy differences are proportions. Lower NLL and higher values for the other discrimination metrics favor M2v3. The [post hoc protocol](reviews/independent-protocol.md) specifies {m["replicates"]:,} paired class-stratified replicates, RNG seed {d["seed"]}. Resampling one common set of row indices for each pair preserves score dependence. Training and validation calibration are held fixed. The intervals are conditional, unadjusted for multiplicity or test reuse, and assume independent rows within class. The full sample violates exact input uniqueness. No p-values or seed-level effects follow from these intervals.

For example, the observed M2v3–B2 AUC difference is {m["full"]["roc_auc"]:.8f} − {b["full"]["roc_auc"]:.8f} = {d["pairs"]["B2"]["full"]["roc_auc"]["estimate"]:.8f}. For each paired draw we recomputed both AUCs and subtracted. The empirical 2.5% and 97.5% quantiles are {d["pairs"]["B2"]["full"]["roc_auc"]["ci95_low"]:.8f} and {d["pairs"]["B2"]["full"]["roc_auc"]["ci95_high"]:.8f}. Zero lies outside this interval. That addresses finite test samples at fixed weights. A training-seed test would require independent fits.

At the full M2v3 R50 and R30 operating points, about {m["false_positives"]["r50"]:,} and {m["false_positives"]["r30"]:,} of {counts[0]:,} background jets survive. For instance, {counts[0]:,} / {m["false_positives"]["r50"]:,} = {m["full"]["r50"]:.2f} at 50% signal efficiency. R30 is sensitive to very few events. In the original {m["replicates"]:,} draws both full-sample rejection intervals against B2 include zero. The filtered R50 interval excludes zero. See the [new simulation](reviews/precision.md) for the numerical uncertainty of those endpoints. Against M2v2 the R50 difference is positive in both analyses, but changes to floors, dropout, decay and horizon occurred together. Its R30 interval excludes zero only after filtering.

## Source and split checks

{t.splits(d)}

Repeat rows count later copies within one split. Cross-split counts include every affected row of the later split. Those categories overlap. Retained means first copy with no match to an earlier split. No training examples were actually removed from past fits. Train-only exclusion left {m["full_n"] - raw["train_test"]:,} Top test jets and gave M2v3 AUC {m["train_excluded"]["roc_auc"]:.6f}. Full filtering leaves {m["filtered_n"]:,} and gives {m["filtered"]["roc_auc"]:.6f}. No QG input repetitions were detected under these match rules. Event relatedness and shared simulation systematics remain possible.

{source_report.finding(d["source_overlap"])} {source_report.conclusion(d["source_overlap"])} [Additional exclusions](reviews/top-source-overlap.md)

{overlap_report.finding(d["overlap_loss"])} [Repeated-input comparisons](reviews/overlap-loss.md)

## Negative controls

{control(d)}

C1a Brier score {a["full"]["brier"]:.6f} is close to the constant predictor’s {0.5**2:.6f}. Its filtered AUC is {a["filtered"]["roc_auc"]:.6f}. These observations are compatible with small but structured residuals. The source-aligned C1b train-exclusion AUC is {perm["train_excluded"]["roc_auc"]:.6f}. Its log odds correlate {perm["source_log_odds_correlation"]:.10f} with permuted M2v2. C1b’s corrected dCor is {perm["mass"]["qcd_dcorr"]:.6f} in a mixed target-zero group. Physical mass claims for this group are invalid.

## Calibration, backgrounds and symmetry

{t.diagnostics(d)}

Mass windows in GeV are {m["mass"]["mass_window_gev"]} for Top and {q["mass"]["mass_window_gev"]} for QG. dCor uses a random negative-class subsample. Its errors reflect a block jackknife only. Jensen–Shannon divergence compares selected to inclusive negative-class histograms within the specified mass ranges. Temperature scaling preserves the mathematical ranking. ECE depends on binning. See the [clipping checks and exact histogram counts](reviews/score-conventions.md).

At γ = 5, M2v3 with jointly transformed reference vectors has mean and maximum relative logit errors {g["rel_logit_err_mean"]:.6g} and {g["rel_logit_err_max"]:.6g}. The mean and maximum probability changes are {g["abs_prob_err_mean"]:.6g} and {g["abs_prob_err_max"]:.6g}. Holding reference vectors fixed gives mean probability change {h["abs_prob_err_mean"]:.6g}. Only the former addresses the joint symmetry. These are aggregate measurements from the [original record](../results/{m["id"]}.json). Its probe and boost prefixes contain {raw["test_prefix_10000_excluded"]:,} of 10,000 and {raw["test_prefix_1024_excluded"]:,} of 1,024 rows excluded by the stricter filter respectively. They are descriptive and share inputs with the original analysis.

## Verification coverage

The maximum absolute discrepancy across independently recomputed full validation and test metrics was {max(max(r["max_abs_errors"]["test"], r["max_abs_errors"]["val"]) for r in errors):.3g}. The largest archived single-model bootstrap discrepancy was {max(r["max_abs_errors"]["bootstrap"] for r in errors):.3g}. The maximum discrepancy in paired summaries was {max(p["archived_ci_max_abs_error"] for p in d["pairs"].values()):.3g}. The [score replay](../scripts/audit_scores.py) checked {sum(r["examples_checked"] for r in errors)} saved example records against labels, scores and multiplicities. An audit-time digest does not reconstruct missing event IDs or prove how a model was trained. See the [evidence guide](../results/README.md) for missing original data.

[Historical pre-audit summary]({OLD}/reports/summary.md) · [Paper](paper.pdf) · [Public results](https://burnycoder.github.io/collider-physics-machine-learning/)
"""


def review_evidence(d):
    """Derive the reviewer’s key quantitative checks from the same signed evidence."""
    inventory = read("_review_scope")
    base = inventory["base"]
    files = inventory["paths"]
    excluded = sum(row["area"] == "prior review excluded" for row in files.values())
    run = d["runs"]
    a, b = run["C1a"], run["C1b"]
    raw = read(b["id"])
    m = run["M2v3"]
    n = d["splits"]["top"]["splits"]["test"]["class_counts"][0]
    n50, n30 = (m["false_positives"][key] for key in ("r50", "r30"))
    return {
        "scope": (
            f"The [original tree](https://github.com/BurnyCoder/collider-physics-machine-learning/tree/{base}) "
            f"has {len(files)} tracked paths, including {excluded} earlier reviews excluded from the analysis. "
            f"The [inventory](../../results/_review_scope.json) records each path and Git blob. "
            f"The [matrix](../runs.md) covers {sum(p.startswith('configs/') for p in files)} configurations. "
            f"The [replay](../../results/_score_audit.json) covers all {len(run)} test evaluations, "
            f"{sum(x['examples_checked'] for x in run.values())} stored examples and "
            f"{sum(x['weights'] is not None for x in run.values())} distinct released models. "
            f"The [input audit](../../results/_split_audit.json) verifies "
            f"{sum(len(s['source_md5']) for s in d['splits'].values())} raw benchmark files."
        ),
        "contrasts": headline(d, "") + (
            f"\n\nAt the main full-sample operating points, approximately {n50:,} and {n30:,} background jets "
            f"survive out of {n:,}. For example, R50 = {n:,} / {n50:,} = {n/n50:.2f}. "
            f"A change of one surviving background jet at R30, holding the cut calculation fixed, "
            f"would move the ratio from {n/n30:.2f} to {n/(n30+1):.2f}. The actual bootstrap "
            "recalculates the signal-efficiency cut in every draw. "
            "[All Top comparisons including calibration and earlier fits](direct-comparisons.md)"
        ),
        "splits": t.splits(d) + "\n\n" + source_report.finding(d["source_overlap"]) + " "
        + source_report.conclusion(d["source_overlap"]) + " [Source groups and scores](top-source-overlap.md)"
        + "\n\n" + overlap_report.finding(d["overlap_loss"]) + " [Matched rows](overlap-loss.md)",
        "controls": control(d) + (
            f"\n\nC1a still scores {a['filtered']['roc_auc']:.6f} AUC after exclusions. Its log-odds "
            f"standard deviation was {a['test_log_odds_sd']:.6f}. Spearman correlations of its score "
            f"with mass and length were {a['score_mass_spearman']:.4f} and {a['score_length_spearman']:.4f}. "
            f"The recorded validation temperature was {a['full']['val_temperature']:.5f}."
            f"\n\nC1b log-odds correlate {b['source_log_odds_correlation']:.10f} with the permuted "
            f"M2v2 values. Realigning the original train-exclusion mask changes its AUC from "
            f"{raw['test_metrics_dedup']['roc_auc']:.6f} to {b['train_excluded']['roc_auc']:.6f}. "
            f"Using the shuffled jet’s mass changes label-zero distance correlation from "
            f"{raw['mass_sculpting']['qcd_dcorr']:.4f} to {b['mass']['qcd_dcorr']:.4f}."
        ),
    }


def render(d):
    """Update the generated parts of the narrative and the complete experiment ledger."""
    audit = d["verification"]
    update(REPORTS / "reviews" / verification.REVIEW, verification.tables(audit))
    sample = verification.headline(audit)
    review = f"[Independent review and sample](reviews/{verification.REVIEW})"
    files, matrix = config_tables(d)
    write(REPORTS / "reviews/training-records.md", trajectories.report(d, files))
    head_to_head.render(d)
    resource_report.render(d)
    source_report.render(d["source_overlap"])
    overlap_report.render(d["overlap_loss"])
    qg = d["qg"]
    qg_reports.render(d)
    early = d["early"]
    early_reports.render(early)
    training_section = "## Early Top training in matched seed blocks"
    ab = d["ablations"]
    ablations.render(ab)
    c = d["controls"]
    rank_report.render(c["ranks"])
    ranking = rank_report.summary(c["ranks"])
    update(REPORTS / "reviews/input-sensitivity.md", sensitivity.generated_sections(d))
    update(REPORTS / "reviews/precision.md", {
        "precis": precision.headline(d), "intervals": precision.comparisons(d), "power": precision.design(d),
    })
    pc = d["probe_check"]
    write(REPORTS / "reviews/paired-readouts.md", paired_readouts.full(d))
    update(REPORTS / "reviews/probe-sensitivity.md", {
        "shapes": probes.shapes(pc), "readouts": probes.readouts(pc),
    })
    status = controls.summary(c)
    if c["replay"]:
        status += "\n\n" + replay_summary(c)
    detail = status + "\n\n" + controls.interpretation(c)
    section = "## Follow-up with shuffled training labels"
    thumb = ""
    if controls.finished(c):
        thumb = "\n\n![AUC at three states on validation jets outside checkpoint selection. Intervals condition on the trained models.](assets/figures/validation_controls.png)"
    if d["replay"]:
        for path, prefix in (
            (ROOT / "README.md", "reports/reviews/"),
            (REPORTS / "progress.md", "reviews/"),
            (REPORTS / "reviews/independent-review.md", ""),
        ):
            extra = (detail if not prefix else status) + f" [Validation control study]({prefix}validation-controls.md)"
            if path.name == "README.md":
                extra += thumb
            extra += "\n\n### Why can shuffled training labels still yield a ranking?\n\n"
            extra += ranking + f" [All assignments and checks]({prefix}control-ranking.md)"
            if path.name == "README.md":
                extra = extra.replace("Our original label control C1a", "C1a")
                extra += "\n\n![Observed and expected AUC on validation panel B under restricted label permutations](assets/figures/rank_reference.png)"
                extra += (
                    "\n\nEach row uses the same validation B jets. **A chose** gives the B score of "
                    "the model selected on a separate panel A. **Fixed final** ignores selection. "
                    "**Joint mean** keeps the observed label counts in each mass and particle-count bin. "
                    "AUC of ½ is the expected ranking under unrestricted random assignment. "
                    "A successful negative control should be close to that value.\n\n" + diag.followup(c)
                )
            if path.name == "progress.md":
                extra += "\n\n" + controls.progress(c)
                extra += (
                    "\n\nThe [paired Top analysis](reviews/direct-comparisons.md) adds comparisons "
                    "with the adapted Particle Flow Network and the earlier design using saved test "
                    "predictions. These are exploratory comparisons of fixed fits."
                )
            if path.name != "progress.md":
                extra += "\n\n### Ranking at similar mass and particle count\n\n"
                extra += sensitivity.headline(d, prefix)
                if path.name == "README.md":
                    extra += "\n\n" + diag.rankings(d)
                    extra += "\n\n![Pooled and within-bin AUC with common support and conditional intervals](assets/figures/conditional_auc.png)"
                else:
                    extra += "\n\n" + sensitivity.physical_text(d)
            if path.name == "progress.md":
                extra += "\n\n### How stable are the rejection intervals?\n\n" + precision.headline(d)
                extra += f" [All endpoints and replication assumptions]({prefix}precision.md)"
            extra += "\n\n### Which jet properties can a linear model read out?\n\n"
            extra += probes.interpretation(pc) + f" [Targets and controls]({prefix}probe-sensitivity.md)"
            if path.name == "README.md" and pc["records"]:
                extra += (
                    "\n\nThe first three columns use the original prefixes and validation-selected ridge penalty. "
                    "The next three use retained rows and fixed penalty one. **Shuffled** and **Mean** "
                    "are our controls for the same FastJet ratio. Compare within each target and task. "
                    "Dashes indicate missing checks.\n\n" + diag.readouts(d)
                    + "\n\n" + paired_readouts.compact(d)
                )
                extra += "\n\n![Test R² with conditional intervals for mass and two definitions of the substructure ratio, including permuted targets and mean predictions](assets/figures/probe_controls.png)"
            extra += "\n\n### What happens if an added component is switched off?\n\n"
            extra += ablations.summary(ab) + f" [All edits and checks]({prefix}ablations.md)"
            if path.name == "progress.md":
                extra += "\n\n" + ablations.schedule(d)
            if path.name == "README.md" and ab["records"]:
                extra += (
                    "\n\nEach row compares a fitted model with itself. Positive loss changes in parentheses "
                    "favor the intact model. The last columns compare it with all three additions removed.\n\n"
                    + diag.edits(d)
                )
                extra += "\n\n![Changes in raw validation loss after removing or halving a contribution. Each panel has its own marked scale.](assets/figures/ablation.png)"
            extra += "\n\n### Quark and gluon jets across simulations\n\n"
            if path.name == "README.md":
                extra += attribution.qg_details(qg, d)
                extra += "\n\n" + qg_reports.images(qg)
            else:
                extra += qg_reports.linked(qg, prefix)
            if path.name == "progress.md":
                extra += "\n\n" + qg_reports.schedule(d)
            extra += "\n\n#" + training_section + "\n\n"
            if path.name == "README.md":
                extra += early_comparisons.readme(early)
                extra += "\n\n" + early_reports.findings(early)
                if early["records"]:
                    extra += "\n\n![Early Top training loss and validation endpoints for every observed arm](assets/figures/early_top.png)"
                if early.get("replay"):
                    extra += "\n\n" + early_reports.replay_summary(early) + (
                        " [Saved and restored scores](reports/reviews/early-factorial.md#release-verification)"
                    )
            else:
                extra += early_reports.linked(early, prefix)
                if path.name == "progress.md":
                    extra += "\n\n" + early_reports.progress(early)
            supplement = replay.findings(d, prefix)
            if path.name == "README.md":
                supplement += (
                    "\n\nUnder a joint boost, jet and reference vectors transform together. Keeping the "
                    "lab references fixed changes the physical comparison. Joint error is mean relative "
                    "logit error. Fractions count jets changing decision at any tested boost. The last "
                    "columns compare the largest absolute probability changes at single and double "
                    "precision on the same jets. Dashes mark unavailable checks.\n\n" + diag.symmetry(d)
                )
            supplement += "\n\n" + extra
            if path.name == "README.md":
                supplement = attribution.tagged(supplement)
            update(path, {"supplement": supplement})
    update(REPORTS / "reviews" / "independent-review.md", review_evidence(d))
    update(
        ROOT / "README.md",
        {
            "main-comparison": head_to_head.main_result(d) + "\n\n" + exposure.compact(d)
            + f"\n\n**CPU reproducibility.** {sample} [Independent review and sample](reports/reviews/{verification.REVIEW})",
            "all-comparisons": head_to_head.remaining(d),
            "verdict": attribution.comparison_table(d),
            "headline": attribution.tagged(
                head_to_head.filtered(d) + "\n\n" + source_report.compact(d["source_overlap"])
                + "\n\n" + overlap_report.compact(d["overlap_loss"])
            ),
            "qg": attribution.qg_headline(qg, d) + "\n\n" + early_comparisons.summary(early),
            "local": attribution.tagged(
                t.overview(d, credit=True) + "\n\n**Experiment reports**  " + links(d, "reports/experiments/")
            ),
            "checks": attribution.tagged(checks(d) + "\n\n" + diag.controls(d)),
            "diagnostics": attribution.tagged(t.diagnostics(d, followup=True)),
            "trajectories": attribution.tagged(diag.trajectory(d)),
            "examples": attribution.tagged(t.examples(d, highlight=True)),
            "references": t.literature(d, compare_local=True),
            "progress": attribution.tagged("\n\n".join([
                progress(d), partial_top(root=True), t.resources(d), "### Follow-up hardware measurements",
                resource_report.context(d), resource_report.samples(d),
            ])),
        },
    )
    update(
        REPORTS / "runs.md",
        {"matrix": matrix, "current": progress(d) + "\n\n" + partial_top(), "resources": t.resources(d, "../"),
         "interventions": "\n\n".join((
             ablations.schedule(d), training_section, early_reports.linked(early, "reviews/"),
             early_reports.progress(early), early_reports.schedule(early),
         )),
         "follow-up": status + "\n\n" + controls.matrix(c) + "\n\n" + controls.progress(c)},
    )
    update(REPORTS / "progress.md", {
        "current": progress(d) + "\n\n" + partial_top(), "resources": t.resources(d, "../"),
    })
    update(ROOT / "docs/datasets.md", {
        "counts": t.splits(d), "jetclass": sensitivity.jetclass_source(),
        "truth": source_report.finding(d["source_overlap"]) + "\n\n" + source_report.policies(d["source_overlap"]),
    })
    additional = []
    for panel in read("_comparison_tables"):
        additional.extend(["## " + panel["heading"], panel["note"]])
        for row in panel["rows"]:
            paper, which = row[-1].split("#")
            row[-1] = f"[{paper} T{which}](https://arxiv.org/pdf/{paper})"
        additional.append(t.table(panel["header"], panel["rows"]))
    update(
        REPORTS / "state-of-the-art-review.md",
        {"references": t.literature(d), "other": "\n\n".join(additional)},
    )
    summary_text = summary(d) + f"\n\n## Independent CPU sample\n\n{sample} {review}\n\n" + partial_top()
    summary_text += "\n\n[Every Top pair, including training time and calibration](reviews/direct-comparisons.md)\n"
    if d["replay"]:
        summary_text += "\n## Verification from the released models\n\n" + replay.findings(d, "reviews/")
    summary_text += f"\n\n{section}\n\n{detail}\n\n[Protocol, scores and uncertainty](reviews/validation-controls.md)"
    summary_text += "\n\n" + ranking + " [Restricted permutations](reviews/control-ranking.md)"
    summary_text += "\n\n## Input checks\n\n" + sensitivity.headline(d, "reviews/")
    summary_text += "\n\n## Bootstrap precision\n\n" + precision.headline(d)
    summary_text += " [All endpoints and replication assumptions](reviews/precision.md)"
    summary_text += "\n\n## Probe definitions\n\n" + probes.interpretation(pc)
    summary_text += " [Targets and controls](reviews/probe-sensitivity.md)"
    summary_text += "\n\n## Fixed-weight interventions\n\n" + ablations.summary(ab)
    summary_text += " [All validation contrasts](reviews/ablations.md)"
    summary_text += "\n\n## QG follow-up\n\n" + qg_reports.linked(qg, "reviews/")
    summary_text += "\n\n" + training_section + "\n\n" + early_reports.linked(early, "reviews/")
    write(REPORTS / "summary.md", summary_text)
    for key, r in d["runs"].items():
        experiment(d, key, r, files[r["id"]])
    screening(d)
    log = [
        "# Experiment index",
        progress(d),
        partial_top("../"),
        "Each test row has a selected checkpoint or an explicitly reused one. Inputs, objective, optimizer, budgets and status are in the [run matrix](../runs.md). The measured classifiers used supervised cross-entropy without a curriculum. The auxiliary regressions use penalized squared error. The [metric guide](../standardized-methods-review.md) explains what each score measures.",
        t.overview(d, "../../"),
        links(d),
        "[Stage 1 validation screens and M1](t1_stage1_screening/experiment.md) · [Learnings](learnings.md) · [Signed differences](../summary.md)",
    ]
    learn = [
        "# What the experiments teach",
        "The [early screens](t1_stage1_screening/learnings.md) motivated a change of architecture and optimizer. Their short horizon and incomplete raw evidence make them exploratory. See the [independent review](../reviews/independent-review.md) for the hypothesis-by-hypothesis assessment.",
    ]
    for name in ("M2v2", "C1b", "C1a", "C2", "M2v3", "B1", "B2", "M4a"):
        r = d["runs"][name]
        purpose, lesson, follow = NOTES[name]
        log.append(f"## [{name} · {r['label']}]({r['id']}/experiment.md)\n\n{purpose} {lesson}")
        learn.append(f"## [{name}]({r['id']}/learnings.md)\n\n{lesson} {follow}")
    for key, run in PAUSED.items():
        record = d["logs"][key]
        best = max(record["validation"], key=lambda e: e["val_roc_auc"])
        finding = (
            f"Latest checkpoint {record['latest_step']:,}, last log step {record['last_log_step']:,}, "
            f"best logged validation AUC {best['val_roc_auc']:.6f} at step {best['step']:,}. "
            "No frozen test result. Progress after the latest saved checkpoint is not resumable from the logs."
        )
        item = (
            "The all-extension prototype changed accumulation settings across restarts. Its validation screens "
            "informed the later recipe. A full test-based pooling or normalization decision is unavailable."
            if key == "M1"
            else "The original B5a attempt remains paused. The new comparison with M4a uses a separate fit. "
                 "A shared nominal seed does not turn these attempts into independent replications."
        )
        log.append(f"## [{key} · paused]({run}/experiment.md)\n\n{finding}")
        learn.append(f"## [{key}]({run}/learnings.md)\n\n{item}")
        folder = EXPERIMENTS / run
        write(
            folder / "experiment.md",
            f"# {key} · paused\n\n{finding}\n\n{item}\n\n"
            f"[Config](../../../configs/{files[run]}) · [Telemetry](../../../results/_provenance.json) · [Learnings](learnings.md)\n\n"
            + t.table(
                ["Step", "Val loss", "Val AUC", "Val R50", "Val R30"],
                (
                    [v[k] for k in ("step", "val_loss", "val_roc_auc", "val_r50", "val_r30")]
                    for v in record["validation"]
                ),
            ),
        )
        write(
            folder / "learnings.md",
            f"# {key} · incomplete evidence\n\n{item}\n\n[Record](experiment.md) · [Plan](../../plan.md)",
        )
    log.extend([section, status, controls.matrix(c, "../"), "[Design, evidence and interpretation](../reviews/validation-controls.md)"])
    learn.extend([section, detail, "[Analysis and limitations](../reviews/validation-controls.md)"])
    for r in c["records"]:
        learn.append(f"[Cell {r['cell']} conclusions]({r['run_id']}/learnings.md)")
    for file, parts in (("experiments", log), ("learnings", learn)):
        parts += [
            "## Shuffling evaluation labels within bins",
            ranking + " [Pooled AUC analysis](../reviews/control-ranking.md)",
            "## Auxiliary readouts",
            probes.interpretation(pc) + " [All measurements and limitations](../reviews/probe-sensitivity.md)",
            "## Fixed-weight interventions",
            ablations.summary(ab) + " [Method and results](../reviews/ablations.md)",
            "## Same-width QG baseline and external evaluation",
            qg_reports.linked(qg, "../reviews/"),
        ]
        if "fit" in qg:
            parts.append(
                f"[Experiment]({qg_reports.RUN}/experiment.md) · [Learnings]({qg_reports.RUN}/learnings.md)"
            )
        parts += [training_section, early_reports.linked(early, "../reviews/")]
        if early["records"]:
            parts.append(early_reports.schedule(early, "../"))
            parts.append(" · ".join(
                f"[Cell {r['cell']} learnings]({r['id']}/learnings.md)" for r in early["records"]
            ))
        parts.append(f"[Pre-audit {file} archive]({OLD}/reports/experiments/{file}.md)")
        write(EXPERIMENTS / f"{file}.md", "\n\n".join(parts))
