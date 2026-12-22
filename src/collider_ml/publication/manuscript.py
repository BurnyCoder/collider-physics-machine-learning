"""Produce the manuscript's tables and quantitative prose from checked evidence."""

import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from . import replay
from .data import REPO, ROOT, write

PAPER = ROOT / "paper"
GENERATED = PAPER / "generated"
TOP = ("M2v3", "B2", "B1", "M2v2", "C2", "C1a", "C1b")
KEYS = ("accuracy", "roc_auc", "nll", "nll_temp_scaled", "r50", "r30")


def tabular(name, spec, header, rows):
    """Use the full text width and let LaTeX allocate the intercolumn space."""
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + spec + "@{}}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"Unmatched table cells in {name}")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    write(GENERATED / f"table_{name}.tex", "\n".join(lines))


def metrics(d):
    """Keep factual macro values linked to the chosen cohort and measured panels."""
    main, control, shuffled, qg = (d["runs"][k] for k in ("M2v3", "C1a", "C1b", "M4a"))
    top = d["splits"]["top"]
    pair = d["pairs"]["B2"]["full"]
    neg = top["splits"]["test"]["class_counts"][0]
    joint = main["boost"]["joint_spurions"]["gamma_5.0"]
    fixed = main["boost"]["fixed_lab_spurions"]["gamma_5.0"]
    mass = main["probes"]["jet_mass"]
    vals = d["logs"]["C1a"]["validation"]
    params = main["config"]["training"]
    # Preserve the observed difference. Bootstrap means of rejection ratios differ.
    values = {
        "TopN": f"{main['full_n']:,}",
        "QGN": f"{qg['full_n']:,}",
        "TopFiltered": f"{main['filtered_n']:,}",
        "TopTrainOverlap": f"{top['rounded']['train_test']:,}",
        "TopValOverlap": f"{top['rounded']['val_test']:,}",
        "TopNeg": f"{neg:,}",
        "PassFifty": str(main["false_positives"]["r50"]),
        "PassThirty": str(main["false_positives"]["r30"]),
        "RejectFifty": f"{main['full']['r50']:.2f}",
        "RejectThirty": f"{main['full']['r30']:.2f}",
        "DeltaAuc": f"{pair['roc_auc']['estimate']:.6f}",
        "DeltaLoss": f"{-pair['nll']['estimate']:.6f}",
        "Repetitions": f"{main['replicates']:,}",
        "RunSeed": str(main["seed"]),
        "ResampleSeed": str(d["seed"]),
        "Steps": f"{params['max_steps']:,}",
        "Prefix": f"{main['prefix']:,}",
        "ControlPrefix": f"{control['prefix']:,}",
        "Every": f"{params['val_interval_steps']:,}",
        "RunHours": f"{main['seconds'] / 3600:.2f}",
        "BaseHours": f"{d['runs']['B2']['seconds'] / 3600:.2f}",
        "FirstVal": f"{vals[0]['val_roc_auc']:.5f}",
        "LastVal": f"{vals[-1]['val_roc_auc']:.5f}",
        "ShuffleAuc": f"{control['full']['roc_auc']:.6f}",
        "RandomAuc": f"{shuffled['full']['roc_auc']:.6f}",
        "ShuffleFiltered": f"{control['filtered']['roc_auc']:.6f}",
        "ControlTemp": f"{control['full']['val_temperature']:.5f}",
        "ControlSD": f"{control['test_log_odds_sd']:.6f}",
        "ControlLoss": f"{control['full']['nll']:.6f}",
        "ChanceLoss": f"{math.log(2):.6f}",
        "PermutationCorr": f"{top['shuffle_train']['correlation']:.6f}",
        "JointMean": f"{joint['rel_logit_err_mean']:.6f}",
        "JointMax": f"{joint['rel_logit_err_max']:.5f}",
        "JointProb": f"{joint['abs_prob_err_mean']:.6f}",
        "JointProbMax": f"{joint['abs_prob_err_max']:.5f}",
        "FixedProb": f"{fixed['abs_prob_err_mean']:.6f}",
        "MassProbe": f"{mass['r2']:.4f}",
        "ProbeN": f"{mass['n_test']:,}",
        "ShortProbeN": f"{main['probes']['tau1']['n_test']:,}",
        "ProbeOverlap": str(top["rounded"]["test_prefix_10000_excluded"]),
        "BoostOverlap": str(top["rounded"]["test_prefix_1024_excluded"]),
        "SampleCap": str(max(len(s["constituents"]) for s in main["samples"])),
        "Samples": str(len(main["samples"])),
    }
    write(
        GENERATED / "metrics_macros.tex",
        "\n".join(f"\\newcommand{{\\{key}}}{{{text}}}" for key, text in values.items()),
    )


def performance(d):
    """Preserve both calibrated and original loss and show the full control panel."""
    runs = d["runs"]
    rows = []
    for k in TOP + ("M4a",):
        r = runs[k]
        m = r["full"]
        link = r"\href{" + f"{REPO}/blob/main/results/{r['id']}.json" + "}{" + k + "}"
        rows.append(
            [
                link,
                f"{r['params'] / 1e6:.3f}",
                f"{m['accuracy']:.3%}".replace("%", ""),
                *(f"{m[s]:.6f}" for s in KEYS[1:4]),
                *(f"{m[s]:.2f}" for s in KEYS[4:]),
            ]
        )
    header = ["Run", "M", r"Acc.\,\%", "AUC", "NLL", "NLL($T$)", "$R_{50}$", "$R_{30}$"]
    tabular("main", "lrrrrrrr", header, rows[:-1])
    tabular("qg", "lrrrrrrr", header, [rows[-1]])

    def difference(pair, metric):
        ci = pair[metric]
        n = 1 if metric in {"r50", "r30"} else 6
        est = ci["estimate"]
        return f"$ {est:+.{n}f}\\,[{ci['ci95_low']:.{n}f},{ci['ci95_high']:.{n}f}]$"

    for name, keys, labels in [
        ("paired", ("nll", "roc_auc"), ("Raw NLL", "AUC")),
        ("tail", ("r50", "r30"), ("$R_{50}$", "$R_{30}$")),
    ]:
        rows = []
        for k in ("B2", "B1", "M2v2"):
            for panel in ("full", "filtered"):
                pair = d["pairs"][k][panel]
                rows.append([k, panel, *(difference(pair, metric) for metric in keys)])
        tabular(name, "llrr", ["Against", "Sample", *labels], rows)


def appendix(d):
    """Distinguish transcribed screens from full test results and unreached arms."""
    rows = []
    for task, s in d["splits"].items():
        e = s["rounded"]
        for p in ("train", "val", "test"):
            a = s["splits"][p]
            rows.append(
                [
                    "Top" if task == "top" else "QG",
                    p,
                    f"{sum(a['class_counts']):,}",
                    f"{a['over_128']:,}",
                    f"{e[p + '_repeats']:,}",
                    f"{e['train_' + p]:,}" if p != "train" else "---",
                    f"{e['val_test']:,}" if p == "test" else "---",
                    f"{e[p + '_retained']:,}",
                ]
            )
    tabular(
        "splits",
        "llrrrrrr",
        ["Task", "Split", "Jets", "Over cap", "Repeats", "In train", "In val", "Retained"],
        rows,
    )
    rows = []
    for k in ("M2v3", "B2", "B1", "M2v2", "C2", "C1a", "M4a"):
        run = d["runs"][k]
        a, b = run["full"], run["mass"]
        rows.append(
            [
                k,
                *(
                    f"{a[x]:.5f}"
                    for x in ("brier", "val_temperature", "ece_raw", "ece_temp_scaled")
                ),
                f"{b['qcd_dcorr']:.4f} $\\pm$ {b['qcd_dcorr_se']:.4f}",
                f"{b['qcd_jsd_eps50']:.4f}",
                f"{b['mass_window_r50']:.2f}",
            ]
        )
    tabular(
        "diagnostics",
        "lrrrrrrr",
        ["Run", "Brier", "$T$", "ECE", "ECE($T$)", "dCor", "JSD", "Win. $R_{50}$"],
        rows,
    )
    names = {
        "step_2500": ["M1", "No coupling", "No pair bias", "Global token", "Joint norm", "B1"],
        "step_5000": [
            "M1",
            "M1, AdamW",
            "B1, Lion",
            "B1, auxiliary inputs",
            "M1, Muon",
            "C3, per-grade",
            "C4, class attention",
            "C1, class attention",
            "B1, Muon",
            "Z, global token",
            "C2, global token",
            "Y, global token",
        ],
    }
    rows = []
    for stage, arms in names.items():
        for arm, raw in zip(arms, d["screen"][stage], strict=True):
            fields = raw[1:] if stage == "step_2500" else raw[4:9]
            rows.append(
                [f"{int(stage[5:]):,}", arm] + [v.strip("`").replace("%", r"\%") for v in fields]
            )
    tabular(
        "ablations",
        "rllrrrr",
        ["Step", "Early arm", "Val. loss", "Accuracy", "AUC", "$R_{50}$", "$R_{30}$"],
        rows,
    )
    rows = []
    for k, log in d["logs"].items():
        if k not in d["runs"]:
            continue
        r = d["runs"][k]
        rows.append(
            [
                k,
                f"{r['trainable']:,}",
                f"{r['prefix']:,}",
                f"{r['best_step']:,}",
                f"{log['latest_step']:,}",
                f"{r['seconds'] / 3600:.2f}",
                f"{log['peak_allocated_gib']:.2f}",
            ]
        )
    tabular(
        "training",
        "lrrrrrr",
        ["Run", "Trainable", "Prefix", "Best", "Latest", "Hours", "Peak GiB"],
        rows,
    )
    # This table describes plans explicitly. No score placeholders that look like zeros.
    tabular(
        "track2",
        "lll",
        ["Proposal", "Required comparator", "Evidence"],
        [
            ["H6a, sign averaging", "Same model, original view", "Unrun"],
            ["H6b, representation fusion", "Both components and stacking", "Unrun"],
            ["Large-model adaptation", "Frozen backbone and tuned control", "Unrun"],
        ],
    )


def followup(d):
    """Report the common cell once, and distinguish B intervals from training effects."""
    from .control_reports import LAST, cohort, design, finished, interpretation, summary

    c = d["controls"]
    done = finished(c)
    steps = c["steps"]
    rows = []
    for r in c["records"]:
        i = r["cell"]
        s, p = cohort(r)
        a = r["selection"]
        points = ["--"] * 4
        if "assessment" in r:
            b = r["assessment"]
            score = b[LAST]["bootstrap"]["roc_auc"]
            points = [
                f"{b['0']['roc_auc']:.4f}",
                f"{b[str(steps[1])]['roc_auc']:.4f}",
                f"{score['estimate']:.4f} [{score['ci95_low']:.4f}, {score['ci95_high']:.4f}]",
                f"{b['selected_minus_final']['estimate']:+.4f}",
            ]
        rows.append([str(i), str(s), str(p), str(a["selected"]), *points])
    parts = [
        r"\newpage",
        r"\section{Validation-only training controls}",
        design(c),
        r"The \repo{reports/reviews/validation-controls.md}{complete analysis} includes the protocol, inputs, "
        r"trajectory logs, conditional randomization reference, filtered selection and examples. "
        r"These are additional controls motivated by the original C1a failure. "
        r"No new test-set outcome enters this appendix.",
        "",
        summary(c),
    ]
    if rows:
        tabular("controls", "rrrrrrrr",
            ["Cell", "Seed", "Perm.", "A step", "B start", f"B {steps[1]}",
             f"B {steps[2]} [95\\% CI]", r"$\Delta$"], rows)
        parts.extend([
            r"\results{controls}{Top validation AUC at fixed steps. Seed controls initialization and order, "
            r"Perm.\ controls the training targets. A step is chosen on the original validation prefix. "
            r"$\Delta$ is selected minus final AUC on B. Missing entries await assessment.}{\scriptsize}",
            "",
        ])
    if done:
        parts.extend([
            r"\plot{validation_controls}{Comparison to constant half-probabilities. Intervals use paired, "
            r"class-stratified jet resampling, conditional on the fitted states. Training variability "
            r"and selection uncertainty lie outside these intervals.}{controlsplot}",
            interpretation(c),
            "",
            r"\textbf{Limits.} This design has two slices sharing a common cell. The same jets enter all "
            r"comparisons. No complete factorial design or simultaneous significance test is implied. "
            r"A negative-control result on B cannot validate the original architecture hypotheses.",
        ])
    return "\n".join(parts)



def input_diagnostics(d):
    """Distinguish a conditional comparison from a causal or full-sample effect."""
    from .sensitivity import BINS, physical_text

    top = d["inputs"]["conditional"]["top"]
    qg = d["inputs"]["conditional"]["qg_exp"]
    check = d["inputs"]["reference"]
    total = sum(int(q["estimates"]) for q in check)
    rows = []
    for key, label in BINS.items():
        subset = top[key]
        diff = subset["adjusted"]["difference"]
        lo, hi = diff["interval"]
        rows.append([
            label.replace("×", r"$\times$"),
            *(f"{n:,}" for n in subset["included"]),
            f"{subset['pooled']['difference']['auc']:+.6f}",
            f"{diff['auc']:+.6f} [{lo:+.6f}, {hi:+.6f}]",
        ])
    tabular("input", "lrrrr", ["Strata", "Background", "Top", "Pooled", "Within strata [95\\% CI]"], rows)
    return "\n\n".join([
        r"\clearpage\section{Physical inputs and conditional ranking}\label{sec:input}",
        r"\textbf{Validity of the mass formula.} " + physical_text(d)
        + r" The \repo{reports/reviews/input-sensitivity.md}{full measurements} include both precisions and the extra check on pairs with nonnegative constituent squares.",
        r"\textbf{Ranking with simple observables.} On the filtered data, decreasing absolute distance from "
        r"\href{https://pdg.lbl.gov/2025/reviews/rpp2024-rev-top-quark.pdf}{172.5 GeV} gives Top AUC "
        f"{top['full']['proximity']['auc']:.4f}. Lower particle count gives QG AUC "
        f"{qg['full']['negative_count']['auc']:.4f}. These are unfitted references.",
        r"\textbf{Comparison within bins.} Retain at least 50 jets per class per bin. Average the bin AUCs "
        r"with weights $w_b$ proportional to signal counts, giving half credit for ties "
        r"(\href{https://pmc.ncbi.nlm.nih.gov/articles/PMC2758790/}{Janes et al.}, Eq.~1). "
        r"At fixed counts use $\sum_b w_b^2\widehat V_b$ with independent strata and paired "
        r"\href{https://pubmed.ncbi.nlm.nih.gov/3203132/}{DeLong} variances $\widehat V_b$. "
        r"The \repo{scripts/verify_auc.R}{pROC check} agrees on all "
        f"{total} area estimates or contrasts and associated variances within " + r"$10^{-10}$.",
        r"\results{input}{Post hoc Top AUC differences, M2v3 minus B2. Pooled uses the same eligible rows "
        r"as each within-bin calculation. Intervals condition on scores and counts.}{\footnotesize}",
        r"\plot{conditional_auc}{The eligible population varies across bin definitions. Predictive information "
        r"remains within bins even for the failed C1a control. The comparison cannot establish "
        r"mass independence or identify an architectural cause.}{conditional}",
    ])



def build_pdf():
    """Build from clean sources without stale auxiliary files or shell escape."""
    cache = ROOT / "tmp/pdfs"
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as tmp:
        work = Path(tmp)
        for name in ("main.tex", "references.bib"):
            shutil.copyfile(PAPER / name, work / name)
        for folder in ("figures", "generated"):
            shutil.copytree(PAPER / folder, work / folder)
        # BibTeX needs the first pass's aux file. Resolve references on two later passes.
        tex = [
            "pdflatex",
            "-halt-on-error",
            "-interaction=nonstopmode",
            "-no-shell-escape",
            "main.tex",
        ]
        for command in [tex, ["bibtex", "main"], tex, tex]:
            output = subprocess.run(
                command, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
            )
            if output.returncode:
                raise RuntimeError(output.stdout.decode(errors="replace")[-3000:])
        log = (work / "main.log").read_text(errors="replace")
        write(cache / "paper.log", log)
        if any(
            s in log
            for s in (
                "undefined references",
                "undefined citations",
                "Overfull",
                "Missing character",
            )
        ):
            raise RuntimeError("Review typography or references in tmp/pdfs/paper.log")
        shutil.copyfile(work / "main.pdf", ROOT / "reports/paper.pdf")


def render(d, *, skip_pdf=False):
    """Render the TeX inputs and optionally compile the downloadable paper."""
    metrics(d)
    performance(d)
    appendix(d)
    write(GENERATED / "supplement.tex", replay.appendix(d) + "\n" + followup(d))
    write(GENERATED / "input_diagnostics.tex", input_diagnostics(d))
    if not skip_pdf:
        build_pdf()
