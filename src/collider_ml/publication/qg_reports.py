"""Report every planned contrast and distinguish the follow-up from the original screen."""

from collider_ml.evaluation.qg_followup import RUN, WEIGHTS

from .data import COLLECTION, HUB, METRICS, REPO, ROOT, update, write
from .qg import DOMAINS, LABELS, MODELS
from .tables import interval, number, table
from .usage import device_text

REVIEW = "qg-comparison.md"


def recovery_note(q):
    """Keep pre-checkpoint execution time outside the reconstructed fit timer."""
    r = q["recovery"]
    return (
        f"An app restart interrupted training before the first validation. The last logged step was "
        f"{r['last']:,} after {r['interrupted_seconds']:.2f} training seconds. Replaying from initialization "
        f"matched all {r['fields']} checked fields in all {r['rows']} log entries at recorded precision. "
        "The interrupted time is additional. This is one initialization."
    )


def interpretation(row, transport=False):
    """Report a sign contradiction even if the corresponding interval crosses zero."""
    from .qg import decision

    result = decision(row, transport)
    observed = result["lower"]
    sign = "contradicts" if result["contradicts"] else "agrees with"
    observed = "An observed tie" if observed == "tie" else f"The lower observed loss for {observed}"
    if result["unresolved"]:
        precision = "The interval includes zero, leaving direction unresolved."
    else:
        smaller = ("Herwig", "Pythia") if transport else ("M4a", "slim")
        precision = f"Both endpoints favor {smaller[int(row['ci95_low'] > 0)]}."
    return f"{observed} {sign} the directional prediction. {precision}"


def conclusion(q):
    """Summarize raw log loss in nats per jet. A fitted baseline has no test score until assessed."""
    text = []
    if "comparison" in q:
        c = q["comparison"]
        paired = c["paired"]["nll"]
        text.append(
            f"On {c['n']:,} Pythia jets, raw log loss was {c['m4a']['nll']:.6f} for M4a and "
            f"{c['slim']['nll']:.6f} for the fresh same-width slim model. M4a minus slim was "
            f"{interval(paired, 'nll', signed=True)} nats per jet. {interpretation(paired)}"
        )
    elif "fit" in q:
        f = q["fit"]
        text.append(
            f"The new slim fit completed {f['total_steps']:,} updates. Step {f['best_step']:,} "
            f"had the highest validation AUC ({max(f['validation_aucs']):.6f}). Frozen test assessment pending."
        )
    else:
        text.append("The original slim QG run B5a remains paused. A fresh same-width fit has started. "
                    "Validation selection and test assessment are pending.")
    if q["transfer"]:
        t = q["transfer"]
        change = t["changes"]["m4a"]["intervals"]["nll"]
        text.append(
            f"Applying the same M4a weights to {t['herwig']['n']:,} Herwig jets changed raw loss by "
            f"{interval(change, 'nll', signed=True)} nats relative to Pythia. {interpretation(change, True)}"
        )
        if "paired" in t["changes"]:
            delta = interval(t["herwig"]["paired"]["intervals"]["nll"], "nll", signed=True)
            contrast = interval(t["changes"]["paired"]["intervals"]["nll"], "nll", signed=True)
            text.append(
                f"On Herwig, M4a minus slim was {delta} nats. The change in this gap was {contrast} nats."
            )
        else:
            text.append("The slim Herwig evaluation is pending.")
    else:
        text.append("External predictions on Herwig are pending.")
    if "comparison" in q:
        text.append(
            "Brackets show pointwise 95% resampling intervals for fixed classifiers. "
            "They quantify finite-sample variation within the simulations. They omit training variability "
            "and uncertainty about the simulators’ agreement with real jets."
        )
    return " ".join(text)


def linked(q, prefix):
    return conclusion(q) + f" [Design, data and contrasts]({prefix}{REVIEW})"


def schedule(d, prefix="reviews/"):
    """Estimate time only for the outstanding work and state the historical basis."""
    from . import resource_report

    q = d["qg"]
    remaining = 4 - len(q["stages"])
    parts = [
        f"**QG follow-up** · {len(q['stages'])}/4 stages archived, {remaining} outstanding. "
        f"[Protocol]({prefix}qg-comparison-plan.md) · [Generator test]({prefix}generator-plan.md) · "
        f"[Evidence]({prefix}{REVIEW}). The original B5a run stays paused."
    ]
    rows = []
    if "fit" in q:
        f, peaks = q["fit"], q["fit"]["peaks"]
        duration = f"{f['elapsed_sec']/3600:.2f} h"
        telemetry = (
            f"{peaks['vram_peak_gb']:.2f} GiB peak allocation, {peaks['vram_reserved_gb']:.2f} GiB max "
            f"sampled reservation, sampled maxima of {peaks['ram_used_gb']:.1f} GiB host RAM and "
            f"{peaks['cpu_percent']:.1f}% host CPU. " + device_text(f["device"])
        )
    else:
        r = d["resources"]
        duration = (
            f"At {r['through']:,}/{r['steps']:,} updates, extrapolated fit time "
            f"{r['elapsed']*r['steps']/r['through']/3600:.1f} h from the first quarter. "
            "Excludes interrupted prefix, throughput may change"
        )
        telemetry = "FP32, local GPU"
    rows.append(["New slim fit on Pythia", duration, telemetry])
    c = q.get("comparison")
    rows.append([
        "Slim on Pythia, one selected state", f"{c['seconds']/60:.1f} min" if c else "Pending",
        f"{c['peak_gib']:.2f} GiB peak allocation" if c else "Freeze and publish first",
    ])
    for key in MODELS:
        log = q["receipts"].get(key)
        rows.append([
            f"{LABELS[key]} on Herwig", f"{log['seconds']/60:.1f} min" if log else "Pending",
            f"{log['end']['vram_peak_gb']:.2f} GiB peak allocation, {log['end']['ram_used_gb']:.1f} GiB host RAM"
            if log else "No adaptation",
        ])
    parts.append(table(["Stage", "Elapsed or estimate", "Resources or constraint"], rows))
    parts.append(recovery_note(q) + f" [Interruption and replay]({prefix}qg-precheckpoint.md)")
    if "resources" in d:
        root = prefix.removesuffix("reviews/") if prefix else "../"
        parts += [
            resource_report.context(d, root),
            resource_report.samples(d, "../"+root),
        ]
    parts.append(
        "The stage timer for Herwig measures input loading, checks and prediction. It excludes Pythia replay "
        "and bootstrap calculations. The separate observation windows can include both. The Pythia assessment "
        "timer includes validation, test prediction and diagnostics through readout fitting. The paired "
        "analysis follows that timer. Host totals cover all processes. Local hardware, no cloud charge. "
        "Energy and monetary cost on the host were not measured."
    )
    return "\n\n".join(parts)


def source_table(q):
    rows = []
    values = q["sources"]
    for domain in ("pythia", "herwig"):
        s = values[domain]
        g, u = (s["multiplicity"][k] for k in ("gluon", "quark"))
        rows.append([
            DOMAINS[domain], f"{s['raw']:,}", f"{s['n']:,}", s["above_cap"],
            f"{g['mean']:.3f} / {g['median']:g}", f"{u['mean']:.3f} / {u['median']:g}", f"{s['count_auc']:.6f}",
            f"{s['min_pt']:.4f} to {s['max_pt']:.4f}", s["outside_pt"],
            f"{s['max_y']:.6f}", s["outside_y"],
        ])
    counts = table(
        ["Test generator", "All", "Kept", ">128", "Gluon mean / median", "Quark mean / median",
         "Count AUC", "pT range (GeV)", "Outside", "Max abs(y)", "At or above 1.7"], rows,
    )
    tests = table(
        ["Momentum check", "Within Herwig", "Train matches", "Val matches", "Test matches", "Herwig retained"],
        ([name, r["herwig_repeats"], r["train_herwig"], r["val_herwig"], r["test_herwig"], f"{r['herwig_retained']:,}"]
         for name, r in values["overlap"].items()),
    )
    return "\n\n".join([
        counts,
        "Ranges and exceedances use all constituents in the massless reconstruction. A few reconstructed "
        "rapidities cross the nominal generator boundary. The reconstructed four-vectors need not equal the "
        "original massive inputs to clustering. We applied no further cuts. Counts describe particles before "
        "truncation. Count AUC ranks the retained jets by the negative count after truncation, breaking ties "
        "with half credit. This comparison alone cannot establish what features the classifiers use.",
        tests,
        "Identity checks ignore particle IDs. The full rule takes the union of exclusions across these checks. "
        "No row match under these definitions would still leave possible correlations through shared events.",
    ])


def point_table(domain, models):
    """Use common columns and indicate calibrated and uncalibrated quantities explicitly."""
    extra = {"val_temperature": "T", "brier": "Brier", "ece_raw": "ECE", "ece_temp_scaled": "ECE(T)"}
    return table(
        [domain, *METRICS.values(), *extra.values()],
        ([LABELS[key], *(number(row[k], k) for k in (*METRICS, *extra))] for key, row in models.items()),
    )


def deltas(items):
    """Keep calibration spread separate from the original interval metrics."""
    extra = {"brier": "Brier", "ece_raw": "ECE", "ece_temp_scaled": "ECE(T)"}
    return "\n\n".join(
        table(["Contrast", *fields.values()],
              ([name, *(interval(rows[k], k, signed=True) for k in fields)] for name, rows in items))
        for fields in (METRICS, extra)
    )


def loss_row(label, r):
    lo, hi = r["ci95"]
    return [label, f"{r['estimate']:+.6f}", f"{r['se']:.6f}", f"[{lo:+.6f}, {hi:+.6f}]"]


def example_table(rows):
    names = list(rows[0]["quark"])
    return table(
        ["Source row", "Simulation label", "Constituents", "Mass (GeV)", *(f"{LABELS[k]} P(quark)" for k in names)],
        ([row["row"], ("Gluon", "Quark")[row["label"]], row["n"], f"{row['mass']:.2f}",
          *(f"{row['quark'][k]:.6f}" for k in names)] for row in rows),
    )



def pythia(d):
    """Report the full verification trail, including a negative comparison."""
    q = d["qg"]
    if "fit" not in q:
        return "Fit pending. The paused B5a prefix is retained separately in the [run matrix](../runs.md)."
    f, ref = q["fit"], d["runs"]["M4a"]
    m = max(f["validation_aucs"])
    parts = [
        f"The slim model had {f['params']:,} parameters ({f['trainable']:,} trainable) against "
        f"{ref['params']:,} in M4a. Its original YAML display name is a historical description. "
        f"At seed {f['seed']}, all {f['visits']:,} visits correspond to {f['epochs']} complete permutations. "
        f"The first unrounded maximum AUC on the {f['prefix']:,}-jet validation prefix was {m:.8f} "
        f"at step {f['best_step']:,} of {f['total_steps']:,}. Checkpoint resumes at steps {f['restarts'] or 'none'}.",
        f"[Fit and telemetry](../../results/qg_followup/fit.json) · [Row order and logits](../../results/qg_followup/trajectory.npz) · "
        f"[Code at fit]({REPO}/tree/{f['code']}) · [Weights]({HUB}{WEIGHTS}) · "
        f"[Selected examples and trajectory](../experiments/{RUN}/experiment.md)",
        "![Training progress and the full validation selection grid](../../assets/figures/qg_fit.png)",
    ]
    if "comparison" in q:
        c = q["comparison"]
        check = c["validation"]
        parts += [
            f"On a fresh evaluation of the same selected weights batched across full validation, "
            f"the prefix AUC was {check['prefix_auc']:.8f}. There were {check['changed_decisions']:,} "
            f"changed decisions compared with selection-time scores and a maximum absolute probability "
            f"difference of {check['max_probability_error']:.3g}. The independent full-validation "
            f"inverse-temperature optimization gave T = {check['refit_temperature']:.6f}. "
            "Reported scores use the original validation fits below.",
            point_table("Pythia", {k: c[k] for k in MODELS}),
            deltas([("M4a − slim", c["paired"])]),
            table(["Analytic check", "Raw loss Δ", "SE", "Normal 95% interval"],
                  [loss_row("M4a − slim", c["loss"])]),
            "Each difference subtracts slim from M4a. Accuracy is a fraction within the named class.",
            table(["Label", "Jets", "M4a loss", "Slim loss", "Raw loss Δ", "M4a acc.", "Slim acc.", "Accuracy Δ"],
                  ([k.capitalize(), f"{r['n']:,}", *(f"{r[m]['nll']:.6f}" for m in MODELS),
                    f"{r['loss_delta']:+.6f}", *(f"{r[m]['accuracy']:.6f}" for m in MODELS), f"{r['accuracy_delta']:+.6f}"]
                   for k, r in c["classes"].items())),
            f"Only M4a was correct on {c['m4a_only_correct']:,} jets. Only slim was correct on "
            f"{c['slim_only_correct']:,}. Examples are the first four jets from each simulation class "
            "in original order within class. Mass and constituent count use the capped input.",
            example_table(c["examples"]),
            "The rows below use the same test prefix. A joint boost transforms all four-vectors, "
            "including reference vectors. Holding references fixed changes the problem. A flip is a jet "
            "whose binary decision changed for at least one tested boost.",
            table(["Transformation", "Jets", "Distinct flips", "Max absolute ΔP(quark)"],
                  ([{"joint_spurions": "Joint FP32", "fixed_lab_spurions": "Fixed references FP32",
                     "joint_double": "Joint FP64"}[k], f"{r['n']:,}",
                    f"{r['any_flips']:,}", f"{r['max_change']:.6g}"]
                   for k, r in c["diagnostics"]["boost"].items())),
            f"The slim wrapper returns one scalar representation for both feature labels. Its "
            f"{c['diagnostics']['readouts']} readouts use the [original target definitions]"
            "(probe-check-plan.md). The [CPU replay](../../src/collider_ml/evaluation/qg_diagnostics.py) "
            "checks the marginal bootstrap summaries against the paired calculation, refits the "
            "readouts, recomputes mass diagnostics and checks the boost sweeps. None selected weights.",
            "[Raw predictions](../../results/qg_followup/predictions.npz) · "
            "[Readout features and boost logits](../../results/qg_followup/diagnostics.npz) · "
            "[Recorded diagnostics](../../results/qg_followup/assessment.json) · "
            "[Paired results](../../results/qg_followup/comparison.json) · "
            "[All paired resamples](../../results/qg_followup/draws.npz)",
        ]
    return "\n\n".join(parts)


def transfer(q):
    """Separate ROC metrics, numerical-cut transfer and a difference of paired contrasts."""
    t = q["transfer"]
    if not t:
        return "No external score yet. The input comparison above uses labels and particle counts only."
    models = list(q["receipts"])
    keys = [*models, *(["paired"] if len(models) == 2 else [])]
    parts = [
        "![Raw losses in each simulation and transfer of validation cuts](../../assets/figures/qg_transfer.png)",
        f"Used {t['repeats']:,} stratified draws per sample with seeds {t['seeds']['pythia']} and "
        f"{t['seeds']['herwig']} for Pythia and Herwig respectively. "
        "We pair by row within a simulation. The difference of gaps is the Herwig M4a-minus-slim "
        "contrast minus the Pythia contrast. It assumes independence across simulations. Passing the "
        "input overlap checks cannot establish event-level independence.",
    ]
    for name in models:
        r = q["receipts"][name]
        model = r["release"]
        parts.append(
            f"**{LABELS[name]}** · Both logits matched exactly on {r['replayed']:,} Pythia validation "
            f"and test rows before external scoring. [Release]({HUB}{model['repo']}/tree/{model['revision']}) · "
            f"[Receipt](../../results/qg_followup/herwig_{name}.json) · "
            f"[Herwig predictions](../../results/qg_followup/herwig_{name}.npz) · "
            f"[Estimates](../../results/qg_followup/generator_{name}.json) · "
            f"[Draws](../../results/qg_followup/generator_{name}_draws.npz)"
        )
    parts += [
        point_table("Herwig", {k: t["herwig"][k]["values"] for k in models}),
        deltas([(f"{domain} · {LABELS[k]}", t[g][k]["intervals"])
                for g, domain in DOMAINS.items() for k in keys]),
        table(["Analytic check", "Raw loss or gap", "SE", "Normal 95% interval"],
              [loss_row(f"{domain} · {LABELS[k]}", t[g][k]["loss"])
               for g, domain in DOMAINS.items() for k in keys]),
        table(["Domain", "Model or contrast", "Gluon loss", "Quark loss"], (
            [DOMAINS[g], LABELS[k], *(f"{t[g][k]['class_loss'][label]:.6f}" for label in ("gluon", "quark"))]
            for g in ("pythia", "herwig") for k in keys
        )),
        "### What happens to a fixed numerical threshold?",
        "Use the validation score at the target descending quark rank, including all ties. "
        "The score is the quark logit minus the gluon logit. Pass counts and pointwise 95% Wilson "
        "intervals condition on the chosen threshold. These rates can differ from efficiencies "
        "at interpolated points on each test ROC curve.",
    ]
    rows = []
    for model, rates in t["cuts"].items():
        for rate, record in rates.items():
            for kind in ("pythia", "herwig"):
                line = [
                    LABELS[model], rate+"%", f"{record['threshold']:.8g}",
                    f"{record['val_quark_pass']:,}/{record['val_quarks']:,}", DOMAINS[kind],
                ]
                for label in ("quark", "gluon"):
                    r = record[kind][label]
                    lo, hi = r["ci95"]
                    line.append(f"{r['pass']:,}/{r['n']:,} · {r['estimate']:.3%} [{lo:.3%}, {hi:.3%}]")
                rows.append(line)
    parts += [
        table(["Model", "Target", "Cut", "Val quarks", "Test", "Quark pass", "Gluon pass"], rows),
        "The first four retained examples of each Herwig class in file order. Counts are before "
        "truncation, mass is from capped massless four-vectors, probabilities are raw.",
        example_table(t["examples"]),
    ]
    return "\n\n".join(parts)


def images(q):
    """Keep all graphics visible in the README, including unfavorable outcomes."""
    rows = ["![Constituent counts for quark and gluon jets from each simulation](assets/figures/qg_counts.png)"]
    if "fit" in q:
        rows.append("![Training histories and validation choices on Pythia](assets/figures/qg_fit.png)")
    if q["transfer"]:
        rows.append("![Fixed classifiers and transfer of validation thresholds](assets/figures/qg_transfer.png)")
    return "\n\n".join(rows)



def validation_examples(q):
    """Report the eight preselected validation examples, without test predictions."""
    return table(
        ["Validation row", "Label", "Count", "Mass (GeV)", "Raw P(quark)", "Prediction"],
        ([r["index"], ("Gluon", "Quark")[r["true_label"]], r["multiplicity"],
          f"{r['jet_mass']:.2f}", f"{r['probabilities'][1]:.5f}", ("Gluon", "Quark")[r["pred_label"]]]
         for r in q["fit"]["samples"]),
    )


def experiment(d):
    """Link the pre-fit recipe, validation trace, anonymous examples and checkpoint."""
    q = d["qg"]
    f = q["fit"]
    base = ROOT/"reports/experiments"/RUN
    intro = (
        "Pythia light-quark versus gluon tagging with the same input features, widths, update budget and "
        "regularization as M4a. We chose the archived B5a recipe to control these settings before training. "
        "Starting anew avoids a mixed trajectory across implementations. Model capacity and cost can differ. "
        "The [warm-up correction](../../../docs/reproducibility.md#training-evaluation-and-restart) "
        "can change the dropout sequence even at the same seed."
    )
    common = [
        f"# Same-width slim QG follow-up · `{RUN}`", intro, conclusion(q),
        "[Analysis](../../reviews/qg-comparison.md) · [Plan](../../reviews/qg-comparison-plan.md) · "
        "[Source YAML](../../../configs/t1_b5a_qg_exp.yaml) · [Learnings](learnings.md) · "
        f"[Fit](../../../results/qg_followup/fit.json) · [Weights]({HUB}{WEIGHTS})",
        schedule(d, "../../reviews/"),
        "## Learning and selection",
        f"Of {f['params']:,} parameters, {f['trainable']:,} were trainable. For each of {f['epochs']} passes "
        f"the recorded order visits each training row once. Select the greatest unrounded ROC AUC on the first "
        f"{f['prefix']:,} validation rows, breaking ties toward the earlier step. The winner was step "
        f"{f['best_step']:,}. The [trace](../../../results/qg_followup/trajectory.npz) preserves each "
        "training row index, the training labels and both logits per validation jet and checkpoint.",
        "![Training and validation trajectories](../../../assets/figures/qg_fit.png)",
        table(["Step", "Logged validation loss", "Accuracy", "AUC from logits", "R50", "R30", "Selected"], (
            [v["step"], v["val_loss"], v["val_accuracy"], f"{auc:.8f}", v["val_r50"], v["val_r30"],
             "yes" if v["step"] == f["best_step"] else ""]
            for v, auc in zip(f["validation"], f["validation_aucs"], strict=True)
        )),
        "First four validation jets in each class at the selected step.", validation_examples(q),
    ]
    if "comparison" in q:
        c = q["comparison"]
        common.extend([
            "## Pythia test",
            point_table("Pythia", {k: c[k] for k in MODELS}),
            deltas([("M4a − slim", c["paired"])]), example_table(c["examples"]),
            "[Both models and intervals](../../reviews/qg-comparison.md) · "
            "[All secondary diagnostics](../../../results/qg_followup/assessment.json) · "
            "[Method guide](../../standardized-methods-review.md)",
        ])
    if "slim" in q["receipts"]:
        common.extend([
            "## External Herwig test",
            point_table("Herwig", {k: q["transfer"]["herwig"][k]["values"] for k in MODELS}),
            example_table(q["transfer"]["examples"]),
            "[Operating points, paired differences and uncertainty](../../reviews/qg-comparison.md#external-evaluation)",
        ])
    write(base/"experiment.md", "\n\n".join(common))
    write(base/"learnings.md", "\n\n".join([
        "# Limits of the same-width comparison", intro, conclusion(q),
        "The original partial run showed how the validation score evolved before interruption. "
        "Substituting its best prefix would compare different training horizons. Even after matching updates, "
        "this comparison leaves different parameter counts, historical code, tuning and training randomness. "
        "Repeat with independent seeds and hold search budgets equal before attributing a difference to the design.",
        "[Evidence](experiment.md) · [Limitations](../../reviews/qg-comparison.md) · "
        "[Paused experiment](../t1_b5a_qg_exp_muon_reg_s42/experiment.md)",
    ]))


def card(q):
    """Generate the separate slim card with relative-free links usable on the Hub."""
    base = REPO + "/blob/main"
    f = q["fit"]
    body = [
        "---\ntags:\n- collider-physics\n- jet-tagging\n- pytorch\n---",
        "# L-GATr-slim on simulated light-quark and gluon jets",
        f"Libor “Burny” Burian · Hypercurious Lab · [Collection]({COLLECTION}) · "
        f"[Study]({REPO}) · [Independent review]({base}/reports/reviews/independent-review.md)",
        f"Experimental same-width baseline `{RUN}`, trained from scratch. "
        f"The network has {f['trainable']:,} trainable parameters ({f['params']:,} total). "
        f"Training used cross-entropy, seed {f['seed']}, "
        f"and {f['total_steps']:,} optimizer updates. Step {f['best_step']:,} maximized validation AUC "
        f"({max(f['validation_aucs']):.6f}) on the first {f['prefix']:,} validation jets. "
        "The display name comes from the earlier B5a configuration. That run remains paused.",
        "[Pythia 8.226](https://doi.org/10.5281/zenodo.3164691) light-flavor sample, locally split by file. "
        "Gluon = 0 and quark = 1 are simulation labels. The model uses massless constituent momenta, "
        "particle categories and charge, plus fixed beam and time vectors. "
        "At most 128 constituents are kept. Output is two logits. Raw probabilities use softmax. "
        "Quark scores rank by the second logit minus the first.",
        conclusion(q) if "comparison" in q else "Frozen test assessment pending. External predictions on Herwig are pending.",
        "## First validation examples", validation_examples(q),
        f"[Method and results]({base}/reports/reviews/{REVIEW}) · [Reproduction]({base}/docs/reproducibility.md) · "
        f"[Original architecture](https://arxiv.org/abs/2512.17011) · [Upstream](https://github.com/heidelberg-hepml/lgatr)",
        f"Use `model_weights.pt` (SHA-256 `{f['weights_sha256']}`) with `config.yaml` and the "
        f"[training implementation]({REPO}/tree/{f['code']}) to restore the state dictionary strictly. "
        "The repo includes validation evidence in `fit.json` and example outputs in `examples.json`. "
        "No optimizer state is distributed.",
        "This model is for simulation studies. Class priors, event selection, generator, input definitions "
        "and detector response can change performance. One seed cannot measure training variability. "
        "Pythia test outcomes for M4a were known before this study. No application to real data is validated.",
        f"In a [separate CPU check]({base}/reports/reviews/independent-2026-12-29.md), this checkpoint "
        "preserved the sampled validation classes but exceeded the "
        f"[fixed logit tolerance]({base}/reports/reviews/validation-sample-plan.md). "
        "This small check cannot estimate the mismatch rate.",
        "Jet-derived material adapted from [Komiske, Metodiev and Thaler](https://doi.org/10.5281/zenodo.3164691) "
        "and [Pathak, Komiske, Metodiev and Schwartz](https://doi.org/10.5281/zenodo.3066475), "
        "under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).",
    ]
    if "recovery" in q:
        body.append(recovery_note(q) + f" [Recovery evidence]({base}/reports/reviews/qg-precheckpoint.md)")
    if "comparison" in q:
        body.append("M4a is our extension. Slim is our local fit of the prior L-GATr-slim architecture. "
                    f"[All paired intervals]({base}/reports/reviews/{REVIEW}) · "
                    f"[Matched readouts]({base}/reports/reviews/paired-readouts.md)")
        body.append(point_table("Pythia", {k: q["comparison"][k] for k in MODELS}))
    if "slim" in q["receipts"]:
        body.append(point_table("Herwig", {k: q["transfer"]["herwig"][k]["values"] for k in MODELS}))
    write(ROOT/f"reports/model-cards/{RUN}.md", "\n\n".join(body))


def render(d):
    """One regeneration command serves every release stage."""
    q = d["qg"]
    update(ROOT/"reports/reviews/qg-precheckpoint.md", {"replay": recovery_note(q)})
    update(ROOT/"reports/reviews"/REVIEW, {
        "finding": conclusion(q), "status": schedule(d, ""),
        "inputs": source_table(q), "pythia": pythia(d), "external": transfer(q),
    })
    update(ROOT/"docs/datasets.md", {"generators": source_table(q)})
    update(ROOT/"reports/runs.md", {"qg": schedule(d)})
    update(ROOT/"reports/plan.md", {"qg": linked(q, "reviews/")})
    if "fit" in q:
        experiment(d)
        card(q)
