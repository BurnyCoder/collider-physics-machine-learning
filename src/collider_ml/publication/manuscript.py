"""Produce the manuscript's tables and quantitative prose from checked evidence."""

import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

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
    write(GENERATED / "supplement.tex", "% Additional audit experiments are separate from the original study.")
    if not skip_pdf:
        build_pdf()
