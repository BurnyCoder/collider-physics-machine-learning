"""Generate the validation-only results, every run page and the public weight card."""

from collider_ml.evaluation.factorial import CODES, DIRECTORY, WEIGHTS, config
from collider_ml.evaluation.factorial_estimates import PRIMARY
from collider_ml.utils import atomic_write_json

from . import early_sensitivity
from .data import HUB, REPO, ROOT, update, write
from .early import ARMS, EFFECT, findings, replay_summary, resource_summary, signed
from .tables import table
from .usage import device_text

REPORTS = ROOT/"reports"
TITLE = "Does enabling each component help during early training?"


def linked(d, prefix):
    summary = " ".join(filter(None, (findings(d), replay_summary(d))))
    return summary + f" [All cells, protocol and limitations]({prefix}early-factorial.md)"


def replay_report(d):
    """Show the saved and restored AUC and logit comparison together for each run."""
    r = d.get("replay")
    if not r:
        return "The [release check](early-replay-plan.md) follows publication of the matrix."
    rows = []
    for cell in d["records"]:
        delta = r["runs"][cell["id"]]
        rows.append([
            cell["cell"], cell["seed"], cell["arm"], f"{delta['saved_auc']:.6f}",
            f"{delta['replayed_auc']:.6f}", f"{delta['same_rows']:,}/{delta['n']:,}",
            f"{delta['probability']['max']:.4g}", delta["changed_decisions"], len(delta["inspect_rows"]),
        ])
    return "\n\n".join([
        replay_summary(d),
        f"[Pinned weights]({HUB}{WEIGHTS}/tree/{r['revision']}) on {r['device']} with PyTorch {r['torch']}. "
        "The last column counts changed decisions or absolute probability differences above 0.0001. "
        "The exact column requires both logits to match. The [procedure](early-replay-plan.md) "
        "checks stored outputs on the same inputs. It cannot establish training reproducibility across "
        "platforms. [All changes](../../results/early_top/replay.npz) · "
        "[Per-run diagnostics](../../results/early_top/replay.json)",
        table(["Cell", "Seed", "CP", "Saved AUC", "Restored AUC", "Exact", "Max abs. Δp",
               "Flips", "Flagged"], rows),
    ])


def progress(d):
    """Report only current counts and measured costs. Avoid a fictitious completion promise."""
    n = len(d["records"])
    text = (
        f"{n}/{d['total']} validation endpoints retained. {d['total']-n} remaining. This status changes "
        "after verification. It cannot show whether a training process is active. The original queue stays paused."
    )
    if n < d["total"]:
        seed, arm = d["schedule"][n]
        text += f" Next in the fixed order is seed {seed}, {ARMS[arm].lower()}."
    info = resource_summary(d)
    if not info:
        return text + " No timing measurements yet for this recipe. No wait is scheduled by the code."
    last = d["records"][-1]
    text += (
        f" Completed cells took {info['seconds']/60:.1f} minutes through endpoint capture. "
        f"The highest recorded GPU allocation was {info['peak']:.2f} GiB and sampled host usage "
        f"reached {info['ram']:.2f} GiB. "
        f"Local hardware, no cloud charges. Energy was not metered. Latest cell {last['cell']}. "
        + device_text(last.get("device"))
    )
    if n < d["total"]:
        text += (
            f" At the running mean this leaves about {info['remaining_seconds']/3600:.2f} hours of fitting "
            "and validation. This excludes upload, rebuild and interruption time."
        )
    return text


def schedule(d, prefix=""):
    """Retain missing cells explicitly. The row order is the specified execution order."""
    rows = []
    for i, (seed, arm) in enumerate(d["schedule"]):
        lead = [str(i+1), str(seed), arm, ARMS[arm]]
        if i >= len(d["records"]):
            rows.append([*lead, "Pending", "—", "—", "—", "—", "—"])
            continue
        r = d["records"][i]
        v = r["values"]
        rows.append([
            *lead, f"[{v['nll']:.6f}]({prefix}experiments/{r['id']}/experiment.md)",
            f"{v['accuracy']:.6f}", f"{v['roc_auc']:.6f}", f"{v['r50']:.2f}", f"{v['r30']:.2f}",
            f"[Record]({prefix}../results/early_top/{r['file']}.json) · "
            f"[Logits]({prefix}../results/early_top/{r['file']}.npz)",
        ])
    return table(["Cell", "Seed", "CP", "Enabled", "Raw NLL", "Accuracy", "AUC", "R50", "R30", "Source"], rows)


def resources(d):
    """The device allocation maximum and host snapshots have different sampling semantics."""
    return table(
        ["Cell", "Time (s)", "Peak allocated (GiB)", "Reserved (GiB)", "CPU (%)", "RAM (GiB)",
         "Restarts", "Device-wide samples"],
        ([str(r["cell"]), f"{r['seconds']:.1f}", f"{r['peak']:.3f}", f"{r['reserved']:.3f}",
          f"{r['cpu']:.1f}", f"{r['ram']:.2f}", str(r["restarts"]),
          device_text(r.get("device"))] for r in d["records"]),
    )


def effects(d):
    """Separate the seed distribution from uncertainty about a new panel of jets."""
    a = d["analysis"]
    n = a["complete_blocks"]
    if not n:
        return "Contrasts require all four fits for the same seed. No complete block yet."
    rows = a["contrasts"]
    primary = [
        table(["Seed", *EFFECT], (
            [str(seed), *(signed(rows[key]["values"][i]) for key in EFFECT)]
            for i, seed in enumerate(d["seeds"][:n])
        )),
        table(["Contrast", "Mean", "Median", "SD", "Jet SE", "Conditional 95% interval"],
              ([EFFECT[key], signed(r["mean"]), signed(r["median"]),
                f"{r['sd']:.6f}" if r["sd"] is not None else "—",
                f"{r['jet']['se']:.6f}" if "jet" in r else "—",
                " to ".join(map(signed, r["jet"]["ci95"])) if "jet" in r else "—"]
               for key, r in rows.items())),
    ]
    if a["tests"]:
        def bounds(item):
            ci = item["probability_ci"]
            return " to ".join(f"{p:.4f}" for p in ci) if ci else "Undefined"

        primary += [
            "The confidence limits in the next table concern the probability of a negative difference "
            "over non-tied seeds. The null assigns equal probability to either sign.",
            table(["Primary", "Negative", "Positive", "Zero", "Exact 95% interval", "Two-sided p", "Holm p"],
                  ([EFFECT[key], str(r["negative"]), str(r["positive"]), str(r["ties"]), bounds(r),
                    f"{r['p_raw']:.7g}", f"{r['p_holm']:.7g}"]
                   for key in PRIMARY for r in (a["tests"][key],))),
            "[Full-precision cell means](../../results/early_top/losses.tsv) · "
            "[Independent calculation in R](../../scripts/verify_factorial_sign.R)",
        ]
    else:
        primary.append("Only complete blocks enter these descriptive summaries. The full tests are withheld.")
    return "\n\n".join(primary)

def examples(d, index):
    """Match the same canonical class-balanced examples across every available arm."""
    block = [r for r in d["records"] if r["block"] == index]
    if not block:
        return "Pending"
    predictions = {r["arm"]: r["examples"] for r in block}
    rows = []
    for i, example in enumerate(block[0]["examples"]):
        keys = ("row", "label", "n", "pt", "mass")
        if any(any(arr[i][k] != example[k] for k in keys) for arr in predictions.values()):
            raise ValueError("Mismatched evaluation examples within a block")
        rows.append([
            str(example["row"]), ("QCD", "Top")[example["label"]], str(example["n"]),
            f"{example['pt']:.2f}", f"{example['mass']:.2f}",
            *(f"{predictions[k][i]['p']:.5f}" if k in predictions else "—" for k in CODES),
        ])
    return table(["Val row", "Label", "Particles", "pT (GeV)", "Mass (GeV)", *CODES], rows)


def recipe(d):
    m = d["panel"]
    source = m["source"]
    cfg = config(1)
    t, opt = cfg["training"], cfg["optimizer"]
    return (
        f"Take the first copy of each distinct training jet ({m['eligible']:,} eligible). "
        f"Draw {d['visits']:,} without replacement by seed. The assessment starts at or above row "
        f"{source['start']:,}, ends at {m['last']:,} and keeps {source['size']:,} jets "
        f"({m['class_counts'][0]:,} QCD and {m['class_counts'][1]:,} top) after removing training matches "
        "and later copies. We checked membership before and after the particle cap, with exact and rounded "
        "unordered momenta. This cannot exclude related events with different constituents.\n\n"
        f"Use the original M2v3 settings with {t['batch_size']} jets per microbatch, {t['grad_accum_steps']} "
        f"microbatches per update, {t['warmup_steps']:,} warm-up steps and the first {d['steps']:,} "
        f"updates of the {t['schedule_steps']:,}-step schedule. The base rates are "
        f"{opt['lr']:.2g} for split Muon and {opt['adamw_lr']:.2g} for auxiliary AdamW. "
        f"Dropout is {cfg['model']['dropout_prob']:.2f} and clipping uses norm {t['grad_clip_norm']:.1f}. "
        "Keep the exact permutation order without sorting training microbatches. The loss is cross-entropy "
        "against the original labels. One validation measurement at the fixed endpoint. No calibration or test assessment."
    )


def experiment(d, r):
    """Every fit keeps its identity and the state of all within-seed comparisons."""
    folder = REPORTS/"experiments"/r["id"]
    row, block, v = r["file"], r["block"], r["values"]
    prior = f"../../../results/early_top/{row}"
    trial = f"[Execution record]({prior}.json) · [Both logits]({prior}.npz)"
    lead = (
        f"Seed {r['seed']}, code {r['arm']} ({ARMS[r['arm']].lower()}). "
        f"{r['n_train'][0]:,} QCD and {r['n_train'][1]:,} top training rows. "
        f"{r['params']:,} parameters, {r['trainable']:,} flagged trainable. "
        "A disabled projection can retain its trainable flag but its gradient signal is zero. "
        "The binary multipliers must also be applied when restoring the weights."
    )
    numbers = table(
        ["Updates", "Raw validation NLL", "Accuracy", "AUC", "R50", "R30", "ECE"],
        [[str(d["steps"]), f"{v['nll']:.6f}", f"{v['accuracy']:.6f}", f"{v['roc_auc']:.6f}",
          f"{v['r50']:.2f}", f"{v['r30']:.2f}", f"{v['ece_raw']:.6f}"]],
    )
    write(folder/"experiment.md", "\n\n".join([
        f"# Early Top fit {r['cell']} · {ARMS[r['arm']]}",
        "[Fixed design](../../reviews/early-factorial-plan.md) · "
        "[Matched analysis and definitions](../../reviews/early-factorial.md) · [Learnings](learnings.md)",
        lead, numbers, trial + f" · [Code]({REPO}/tree/{r['revision']}) · [Weights]({HUB}{WEIGHTS}/tree/main/{r['id']})",
        f"Wall time to capture {r['seconds']:.1f} s on {r['gpu']}. Peak allocated {r['peak']:.2f} GiB. "
        f"{device_text(r.get('device'))} "
        f"Sampled maxima for host CPU and RAM were {r['cpu']:.1f}% and {r['ram']:.2f} GiB. "
        f"Retained {r['restarts']} interrupted training logs. No cloud billing.",
        "## Examples from the same validation panel",
        "First four jets per class in panel order, interleaved by label. The columns give the raw "
        "probability of a top jet. The two digits enable coupling and pair bias, in that order. "
        "Dashes mark unmeasured cells. Counts and kinematics use the capped input.",
        examples(d, block),
    ]))
    a = d["analysis"]
    if block <= a["complete_blocks"]:
        changes = " · ".join(f"{EFFECT[k]} {signed(a['contrasts'][k]['values'][block-1])}" for k in PRIMARY)
        conclusion = (
            f"Paired effects in this seed block, in nats per jet — {changes}. A negative main effect "
            "is a lower loss with the corresponding component enabled. The interaction measures how much "
            "the effect of coupling changes when pair bias is enabled. One seed cannot establish consistency."
        )
    else:
        conclusion = "At least one comparison in this seed is pending. No factorial effect is inferred here."
    write(folder/"learnings.md", "\n\n".join([
        f"# Early Top fit {r['cell']} · interpretation", trial, conclusion,
        "All four fits retain identical tensor shapes and use a common start within the seed. "
        "The comparison changes the influence of a component during optimization as well as inference. "
        "It leaves variation in effective capacity. [Results and limits](../../reviews/early-factorial.md) "
        "· [Fit and matched examples](experiment.md)",
    ]))

def card(d):
    """Describe the masked models and provide executable restoration instructions on the Hub."""
    base = REPO+"/blob/main/"
    return "\n\n".join([
        "---\nlibrary_name: pytorch\ntags:\n- jet-tagging\n- collider-physics\n- ablation-study\n---\n\n"
        "# Top tagging · early training checkpoints",
        findings(d),
        replay_summary(d) or "The separate release verification will follow the last fit.",
        "The models classify simulated jets as QCD background (0) or hadronic top (1) on the "
        "[Top Tagging Reference Dataset](https://doi.org/10.5281/zenodo.2603256). Use these weights "
        "to study optimization at the fixed early endpoint. They are unsuitable for detector data, "
        "discovery claims or choosing hyperparameters on this panel. Earlier validation access, "
        "the short horizon, the original training-label control failure and dependence between "
        "related jets limit generalization.",
        f"[Protocol]({base}reports/reviews/early-factorial-plan.md) · "
        f"[Results and conditions]({base}reports/reviews/early-factorial.md) · "
        f"[Data and usage]({base}docs/reproducibility.md)",
        early_sensitivity.counts(d) + " We calculate the stricter losses from recorded logits. "
        f"[Both panels for every model]({base}reports/reviews/early-factorial.md#repeated-signal-momenta)",
        "The first digit controls both additional scalar–vector projections. The second controls "
        "the extra attention bias. The model builder installs the prescribed multipliers, which "
        "are not part of the tensor state. Keep each config with its own weight file. The first "
        "column below is the folder containing `config.json`, `fit.json`, `model_weights.pt` and "
        "`examples.json`. Examples interleave the first four jets in each class on the filtered panel. "
        "Example indices are panel-local. Use the indices in the linked logits file for source rows.",
        table(["Folder", "Cell", "CP", "Validation NLL", "AUC", "Logits"],
              ([f"`{r['id']}`", str(r["cell"]), r["arm"], f"{r['values']['nll']:.6f}",
                f"{r['values']['roc_auc']:.6f}", f"[NPZ]({base}results/early_top/{r['file']}.npz)"]
               for r in d["records"])),
        "To restore, use the [project environment]("+base+"docs/reproducibility.md) and a local "
        "download of one run folder. The SHA-256 of every tensor archive appears in its fit record.",
        "```python\nimport hashlib, json, logging, torch\nfrom pathlib import Path\n"
        "from collider_ml.pipeline import build_model_phase\n"
        "from collider_ml.release import release_inputs\n\n"
        f"folder = Path('{d['records'][0]['id']}')\n"
        "cfg = json.loads((folder/'config.json').read_bytes())\n"
        "fit = json.loads((folder/'fit.json').read_bytes())\n"
        "weights = folder/'model_weights.pt'\n"
        "assert cfg == fit['config'] and hashlib.sha256(weights.read_bytes()).hexdigest() == fit['weights_sha256']\n"
        "spec, collate = release_inputs(cfg)\n"
        "model = build_model_phase(cfg, spec, {}, logging.getLogger())\n"
        "model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)\n"
        "model.eval()\n```",
    ])


def render(d):
    """Regenerate derivative tables only after all published cells pass offline checks."""
    raw, a = d["records"], d["analysis"]
    figures = ""
    if raw:
        for record in raw:
            experiment(d, record)
        write(REPORTS/"model-cards/early-top.md", card(d))
        figures = (
            "\n\n![Early training and all observed cell losses](../../assets/figures/early_top.png)\n\n"
            f"[Model archive]({HUB}{WEIGHTS}) · [Computed contrasts](../../results/early_top/analysis.json)"
        )
        atomic_write_json(DIRECTORY/"analysis.json", a)
        atomic_write_json(DIRECTORY/"truth_sensitivity.json", d["sensitivity"])
        figures += " · [Stricter subset](../../results/early_top/truth_sensitivity.json)"
    if a["tests"]:
        # Keep the treatment code as a two-character column for base R. Decimal
        # precision preserves all binary64 cell means on the return trip.
        write(DIRECTORY/"losses.tsv", "\n".join([
            "seed\tcode\tnll", *(f"{r['seed']}\t{r['arm']}\t{r['values']['nll']:.17g}" for r in raw)
        ]))
    if (DIRECTORY/"losses.tsv").exists() != bool(a["tests"]):
        raise ValueError("A full-matrix result was left behind in a partial study")
    update(REPORTS/"reviews/early-factorial.md", {
        "status": findings(d)+figures, "recipe": recipe(d), "matrix": schedule(d, "../"),
        "truth": early_sensitivity.report(d),
        "replay": replay_report(d),
        "effects": effects(d), "costs": progress(d)+("\n\n"+resources(d) if raw else ""),
    })
