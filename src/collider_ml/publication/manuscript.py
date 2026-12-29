"""Produce the manuscript's tables and quantitative prose from checked evidence."""

import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from . import rank_report, replay
from .data import REPO, ROOT, read, write
from .early_paper import blocked_training
from .qg_paper import estimate, generator_check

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
    sample = d["verification"]["totals"]
    # Preserve the observed difference. Bootstrap means of rejection ratios differ.
    values = {
        "SamplePairs": str(sample["n"]),
        "SampleOutside": str(sample["flagged"]),
        "SampleChanged": str(sample["changed"]),
        "JointWins": str(d["verification"]["wins"]),
        "JointBlocks": str(d["early"]["analysis"]["complete_blocks"]),
        "FirstPartial": f"{read('_partial_top')['last_training_step']:,}",
        "SecondPartial": f"{read('_partial_top_followup')['last_training_step']:,}",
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
        "SimulationCount": f"{d['precision']['length'] * d['precision']['blocks']:,}",
        "SimulationFull": "[" + ", ".join(f"{z:+.2f}" for z in d["precision"]["panels"]["full"]["B2"]["r50"]["pooled"]) + "]",
        "SimulationKept": "[" + ", ".join(f"{z:+.2f}" for z in d["precision"]["panels"]["filtered"]["B2"]["r50"]["pooled"]) + "]",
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
    if "comparison" in d["qg"]:
        gap = d["qg"]["comparison"]["paired"]["nll"]
        values["QGLossComparison"] = estimate(gap)
    write(
        GENERATED / "metrics_macros.tex",
        "\n".join(f"\\newcommand{{\\{key}}}{{{text}}}" for key, text in values.items()),
    )


def performance(d):
    """Preserve both calibrated and original loss and show the full control panel."""
    runs = d["runs"]

    def row(name, source, params, m):
        return [
            r"\href{" + f"{REPO}/blob/main/results/{source}.json" + "}{" + name + "}",
            f"{params / 1e6:.3f}",
            f"{m['accuracy']:.3%}".replace("%", ""),
            *(f"{m[s]:.6f}" for s in KEYS[1:4]),
            *(f"{m[s]:.2f}" for s in KEYS[4:]),
        ]

    rows = [row(k, runs[k]["id"], runs[k]["params"], runs[k]["full"]) for k in TOP + ("M4a",)]
    header = ["Run", "M", r"Acc.\,\%", "AUC", "NLL", "NLL($T$)", "$R_{50}$", "$R_{30}$"]
    tabular("main", "lrrrrrrr", header, rows[:-1])
    qg = d["qg"]
    qg_rows = [rows[-1]]
    if "comparison" in qg:
        qg_rows.append(row("Slim", "qg_followup/comparison", qg["fit"]["params"], qg["comparison"]["slim"]))
    tabular("qg", "lrrrrrrr", header, qg_rows)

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


def direct_comparisons(d):
    """Keep earlier and current designs visible on both samples, including negative results."""
    data = d["direct"]
    rows = []
    for pair, full in data["full"].items():
        left, right = pair.split("-")
        for sample, scores in (("All", full), ("Filtered", data["filtered"][pair])):
            cells = []
            for key, factor, n in (("accuracy", 100, 3), ("nll", 1, 5), ("brier", 1, 5)):
                a, b, c = [factor*scores[key][k] for k in ("estimate", "ci95_low", "ci95_high")]
                cells.append(f"${a:+.{n}f}\\,[{b:+.{n}f},{c:+.{n}f}]$")
            rows.append([left, right, sample, *cells])
    tabular("direct", "lllrrr", ["Ours", "Ref.", "Test", "Accuracy (pp)", "NLL", "Brier"], rows)
    return "\n".join([
        r"\newpage",
        r"\section{Pairwise comparisons of the fitted Top classifiers}",
        r"We extended the analysis after the original test scores were known. The "
        r"\repo{reports/reviews/direct-comparisons-plan.md}{analysis plan} preceded the additional "
        r"resampling. M2v3 and M2v2 are our later and earlier designs. B1 and B2 are local fits of "
        r"L-GATr-slim \citep{petitjean2025lgatrslim} at the original and a wider scalar width. "
        r"C2 is the detector-input adaptation of PFN \citep{komiske2019efn} with a shorter training budget.",
        "",
        r"\results{direct}{Left minus reference. Positive accuracy differences in percentage points "
        r"(pp) and negative raw log loss or Brier differences favor the left model. Brackets give "
        r"pointwise 95\% paired bootstrap intervals at fixed weights.}{\scriptsize}",
        "",
        r"\paragraph{Interpretation.} M2v3 has higher accuracy and lower raw log loss and Brier "
        r"score than both slim baselines on each panel. The earlier M2v2 has higher raw log loss "
        r"than both. Under the available budgets both designs outperform the local PFN on those "
        r"three measures. These comparisons cannot separate design from training or search effort. "
        r"Comparing M2v3 with M2v2 also changes regularization and schedule.",
        "",
        r"\paragraph{Scope.} We recomputed all five models on the same resampled indices for each "
        rf"of {data['repeats']:,} draws per panel, preserving each class count. The differences use "
        r"the same draws within each pair. The \repo{reports/reviews/direct-comparisons.md}{complete "
        r"tables} give both scores, temperature scaling, AUC, operating points and wall time. "
        r"The binned calibration error was slightly higher for M2v3 than B2 on the original test. "
        r"Both corresponding resampling ranges include zero. Binning and finite samples can bias this "
        r"statistic \href{https://proceedings.mlr.press/v151/roelofs22a.html}{(Roelofs et al., 2022)}. "
        r"We report its spread descriptively. None of these intervals corrects for multiple comparisons, "
        r"model selection, dependence among jets or variation across training seeds.",
    ])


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
        r"The \repo{reports/reviews/validation-controls.md}{full analysis} gives the protocol, "
        r"selection checks, label-randomization reference and examples.",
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
            r"$\Delta$ is selected minus final AUC on B.}{\scriptsize}",
            "",
        ])
    if done:
        parts.extend([
            r"\plot{validation_controls}{Comparison to constant half-probabilities. Intervals use paired, "
            r"class-stratified jet resampling, conditional on the fitted states. Training variability "
            r"and selection uncertainty lie outside these intervals.}{controlsplot}",
            interpretation(c),
            "",
            r"The same jets enter all comparisons. The design is not fully factorial and cannot "
            r"validate the original architecture hypotheses.",
        ])
    return "\n".join(parts)



def control_verification(c):
    """Distinguish a directly checked first update from checks of the fitted functions."""
    from .control_check import replay_summary

    data = c["replay"]
    if not data:
        return ""
    rows = []
    for r in c["records"]:
        v = data["runs"][r["run_id"]]["first"]
        a, b = v["assigned"], v["original"]
        rows.append([
            str(r["cell"]), f"{v['different_targets']}/{v['n']}",
            *(f"{x['loss_ce']:.6f}" for x in (v["logged"], a, b)),
            *(f"{x['grad_norm']:.5f}" for x in (v["logged"], a, b)),
        ])
    tabular("first_step", "rrrrrrrr", [
        "Cell", "Different", "CE log", "Shuffled", "Original",
        r"$\|g\|$ log", "Shuffled", "Original",
    ], rows)
    checks = list(data["runs"].values())
    metrics = [v for x in checks for panel in x["panels"].values() for v in panel.values()]
    identity = max(r["first"][k]["identity_error"] for r in checks for k in ("assigned", "original"))
    return "\n\n".join([
        r"\newpage" "\n" r"\section{An independent check of the first training batch}",
        r"The recorded assignment is evidence of what the training code was asked to do. "
        r"The loss and its gradient provide a second check of which targets it consumed. "
        r"The \repo{reports/reviews/control-replay-plan.md}{post hoc protocol} fixed "
        r"these checks after the first assessments and before the independent recalculation.",
        r"For each initialization, we take the first complete optimizer batch in saved order. "
        r"For the same forward pass we differentiate mean cross-entropy (CE) once with the "
        r"shuffled targets and once with the original labels. The calculation uses eager "
        r"\href{https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html}{autograd} "
        r"in place of the captured CUDA training graph. It makes no parameter update. "
        r"The pre-clipping norm combines the accumulated gradients over trainable parameters. "
        r"For label $y$ and logit difference $s$ we also calculate the loss directly in FP64,",
        r"\[\ell(y,s)=\log(1+\exp[(1-2y)s]).\]",
        f"The maximum absolute difference in microbatch mean loss was {identity:.3g} nats. "
        r"For the comparison with rounded log entries we allowed absolute errors of "
        r"$10^{-5}$ in CE and $10^{-4}+10^{-5}\lVert g\rVert_2$ in gradient norm.",
        r"\results{first_step}{First optimizer batch of each diagnostic fit. Different counts "
        r"rows whose assigned label changed. Log columns reproduce the rounded training record. "
        r"The following columns give the corresponding eager calculations.}{\scriptsize}",
        replay_summary(c),
        r"\paragraph{Replay of both validation panels.} We verify the SHA-256 digest of each "
        r"public state dictionary against its training record before loading. "
        f"The maximum changes were {max(m['logits']['max'] for m in metrics):.3g} in a logit, "
        f"{max(m['probability']['max'] for m in metrics):.3g} in positive probability and "
        f"{max(abs(m['saved_auc']-m['replayed_auc']) for m in metrics):.3g} in AUC. "
        r"See the \repo{reports/reviews/validation-controls.md}{state-by-state checks}, "
        r"\repo{results/controls/replay.json}{source revision and discrepancies} and "
        r"\repo{scripts/audit_controls.py}{reconstruction code}.",
    ])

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
        r"\href{https://pdg.lbl.gov/2024/reviews/rpp2024-rev-top-quark.pdf}{172.5 GeV} gives Top AUC "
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



def simulation_precision(d):
    """Distinguish Monte Carlo variation at the rejection endpoints from variation across fits."""
    result = d["precision"]
    blocks, length = result["blocks"], result["length"]

    def ci(bounds):
        return f"[{bounds[0]:+.2f}, {bounds[1]:+.2f}]"

    rows = []
    for model in result["models"][1:]:
        for panel in ("full", "filtered"):
            for key in result["metrics"]:
                x = result["panels"][panel][model][key]
                old = d["pairs"][model][panel][key]
                rows.append([
                    model, panel, key.upper(), ci((old["ci95_low"], old["ci95_high"])),
                    ci(x["pooled"]), ci(x["mc"][0]), f"{x['lower_positive']}/{blocks}",
                ])
    tabular("simulation", "lllrrrr", [
        "vs.", "Sample", "Metric", f"{length:,} draws", f"{length*blocks:,} draws",
        "MC lower", "Positive",
    ], rows)
    checks = result["power"]["checks"]
    tabular("power", "rrrrr",
        ["Pairs", "Level", "Power", r"Required $|\delta|$", "R check"],
        [[str(a["pairs"]), f"{a['alpha']:.6f}", f"{a['target']:.2f}", f"{a['required']:.4f}",
          f"{a['r_shift']:.4f}"] for a in checks],
    )
    return "\n\n".join([
        r"\newpage" "\n" r"\section{Interval precision and replication limits}\label{sec:precision}",
        r"The original intervals were visible when we fixed this "
        r"\repo{reports/reviews/precision-plan.md}{post hoc calculation}. "
        rf"We generated {blocks} new blocks of {length:,} paired draws per sample with "
        r"the same within-class sampling and a fresh signal cut on each draw. "
        r"The block count describes numerical variability, not repeated training. "
        r"See \href{https://arxiv.org/abs/1411.5279}{Hesterberg, Sec.~3.6}.",
        r"\results{simulation}{M2v3 minus comparator. Both draw columns report 95\% jet intervals. "
        r"MC lower is a pointwise 95\% Monte Carlo interval for the lower bootstrap quantile. "
        r"Positive counts blocks whose lower endpoint exceeded zero.}{\scriptsize}",
        r"For a conditional bootstrap quantile at probability $p$, let $l,u$ be the "
        r"2.5th and 97.5th percentiles of a binomial count with size equal to the pooled "
        r"draw count and probability $p$. We use order statistics $l$ and $u+1$ "
        r"(one-based). This bound can be conservative at jumps. More draws cannot repair "
        r"unmeasured training variability or event dependence. "
        r"\repo{reports/reviews/precision.md}{All endpoints, assumptions and checks}.",
        r"\subsection*{What the planned seed counts could detect}",
        r"As an illustration assume independent normal paired differences with mean $\mu$, "
        r"SD $\sigma>0$ and $\delta=\mu/\sigma$. With $n$ pairs the squared t statistic has "
        r"a \href{https://docs.scipy.org/doc/scipy/tutorial/stats/continuous_ncf.html}"
        r"{noncentral F distribution} with degrees of freedom $(1,n-1)$ and "
        r"noncentrality $n\delta^2$. We solve for the standardized effect at the target power "
        r"and verify against \repo{scripts/verify_power.R}{R with both tails included}.",
        r"\results{power}{Power for one paired contrast at a nominal level or the first "
        r"threshold under Holm for six tests. The last column independently recomputes "
        r"the required standardized effect.}{\small}",
        r"The study contains no estimate of the paired training variance from independent "
        r"replications of the benchmark. This calculation gives neither observed power "
        r"nor a guarantee about joint hypotheses or the planned Welch comparison.",
    ])


def probe_definitions(info):
    """Make changes to measurement, sample and regularization explicit in the paper."""
    records = info["records"]
    if not records:
        return ""
    rows = []
    for model, record in records.items():
        s = record["scores"]
        rows.append([
            model, "Top" if record["task"] == "top" else "QG",
            f"{s['jet_mass']['n_test']:,}", f"{s['tau32']['n_test']:,}",
            f"{record['replay']['tau32']['r2']:.4f}", f"{s['tau32']['full']:.4f}",
            *(f"{s[k]['fixed']['estimate']:.4f}" for k in ("tau32", "kt_tau32", "jet_mass")),
        ])
    tabular("readouts", "llrrrrrrr",
            ["Model", "Task", r"$n_M$", r"$n_\tau$", "CV", "Unit", "Kept", r"$k_t$", "Mass"], rows)
    top, qg = (info["panels"][k+"-test"]["targets"]["tau32"] for k in ("top", "qg_exp"))
    first = next(iter(records.values()))
    message = ""
    if "randomization" in info:
        controls = info["randomization"]
        row = controls["runs"]["M2v3"]["scores"]["jet_mass"]
        original = records["M2v3"]["scores"]["jet_mass"]["permuted"]["estimate"]
        message = (
            rf" For M2v3 mass, {row['positive']:,} of {controls['repeats']:,} further validation "
            rf"shuffles gave positive test $R^2$ and {row['at_least_first']:,} reached the first "
            rf"shuffled value ({original:.4f}) or higher. These are conditional frequencies."
        )
    return "\n\n".join([
        r"\newpage" "\n" r"\section{Sensitivity to the definition of a linear probe}",
        r"Local centroids minimize squared distances at fixed assignments. The observable uses "
        r"first powers. Our \repo{reports/reviews/probe-check-plan.md}{reference} uses "
        r"\href{https://fastjet.fr/contrib/}{FastJet contrib}, exclusive $k_t$ axes, four-vector "
        r"recombination, rapidity and periodic azimuth \citep{thaler2011nsubjettiness}. "
        r"For $\tau_3/\tau_2$, changing axes and coordinates gives Spearman correlations of "
        rf"{top['spearman']:.4f} on Top and {qg['spearman']:.4f} on QG.",
        r"\results{readouts}{Test $R^2$ for the local ratio at cross-validated (CV) or unit ridge "
        r"penalty. Kept refits the latter on retained rows. The last two columns use the reference "
        r"ratio and jet mass on retained rows. Counts are retained test sizes.}{\small}",
        r"\plot{probe_controls}{Pointwise intervals from "
        rf"{first['repeats']:,} shared test resamples per row set and fixed fit. Only validation "
        r"targets are shuffled. Negative $R^2$ means higher squared error than the test mean.}{readouts}",
        r"Filtering changes the sample and fitted validation scaler. Target variances also differ. "
        r"Retained jets can still share truth momenta. Pooled $R^2$ can reflect class separation "
        r"as well as variation within each class. "
        r"The \repo{reports/reviews/probe-sensitivity.md}{full results} measure linear access, "
        r"without identifying causal use." + message,
    ])


def fixed_interventions(records):
    """Keep the original hypothesis comparisons separate from these direct changes."""
    from .ablations import number

    if not records:
        return ""
    rows = []
    extra = ""
    if "M2v3" in records:
        model = records["M2v3"]
        counts = model["decisions"]["pair+sv+vs"]
        joint = model["scores"]["states"]["pair+sv+vs"]
        extra = (
            r"\textbf{Single threshold versus ranking.} A post hoc check of M2v3 after all three removals "
            rf"found {counts['positive']:,} positive predictions at the original cut. Its largest logit "
            rf"difference was {counts['max']:.3f}. Its AUC was {joint['roc_auc']:.6f}. AUC uses ranks, "
            r"so even scores entirely below zero can retain discrimination."
        )
    for key, record in records.items():
        s = record["scores"]
        metrics = s["states"]
        rows.append([
            key, f"{s['n']:,}", f"{metrics['intact']['nll']:.6f}",
            *(number(metrics[k]["difference"]["estimate"]) for k in ("pair", "sv", "vs", "pair+sv+vs")),
            f"{metrics['pair+sv+vs']['changed_decisions']:,}",
        ])
    tabular("intervention", "lrrrrrrr",
            ["Model", "Jets", "Intact", "Pair", r"$S\to V$", r"$V\to S$", "Joint", "Flips"], rows)
    return "\n\n".join([
        r"\newpage" "\n" r"\section{Component removal in fixed classifiers}",
        r"This \repo{reports/reviews/ablation-plan.md}{post hoc protocol} tests reliance in a trained "
        r"network by intervening on its computation, as in \href{https://arxiv.org/abs/1905.10650}"
        r"{inference-time masking}. We set the pair-bias gates, the projection from scalars "
        r"to vector gates or the projection from inner products to scalars to zero in every block. "
        r"We also evaluate the joint removals and halve each contribution separately.",
        r"\results{intervention}{Raw validation log loss in nats (Intact) and its paired changes after "
        r"removal. Joint removes all three. Flips counts changed decisions for that edit. "
        r"C1a uses shuffled training labels. M4a is a separate QG fit.}{\scriptsize}",
        r"\plot{ablation}{Validation jets after overlap exclusions. Each model has its own marked scale. "
        r"Intervals use the within-class variance of paired differences.}{fixed}",
        r"\textbf{Structural checks.} In the last block the global query has zero pair bias, "
        r"and the scalar readout ignores the final vector update. Changing only those pair "
        r"gates or replacing the final scalar-to-vector projection by a rectangular identity "
        r"left both logits unchanged on every original validation row. We verified that the "
        r"edits changed the parameters and restored them after each calculation.",
        extra,
        r"\textbf{Limits.} Validation was used for checkpoint selection. Removing a learned path "
        r"can also create unusual hidden states. These changes do not estimate the effect of "
        r"training an alternative architecture. See the \repo{reports/reviews/ablations.md}"
        r"{full contrasts, nonadditivity checks and examples} for all conditions.",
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


def independent_checks(checks):
    """Keep the saved test contrast separate from inference on validation examples."""
    tabular("discordant", "llrrrrrr",
            ["Panel", "Prior", "Jets", "M2v3 only", "Prior only", "Acc. (pp)", "AUC", "Loss"],
            [[r["panel"], r["baseline"], f"{r['n']:,}", f"{r['only_main']:,}", f"{r['only_baseline']:,}",
              f"{100*r['delta']['accuracy']:+.3f}", f"{r['delta']['roc_auc']:+.6f}",
              f"{r['delta']['nll']:+.6f}"] for r in checks["pairs"]])
    tabular("cpu_sample", "lrrrrrrr",
            ["Model", "Pairs", "Exact", "Outside", "Flips", "Logit", "Margin", "Probability"],
            [[r["model"], *(str(r[k]) for k in ("n", "exact", "flagged", "changed")),
              *(f"{r[k]:.5g}" for k in ("logit", "margin", "probability"))] for r in checks["models"]])
    return r"""
\clearpage
\subsection{Independent checks on paired decisions and released weights}
The \repo{reports/reviews/independent-checks-plan-2026-12-29.md}{post hoc checks} ask two questions.
Do the saved scores imply the published performance differences? Do current CPU predictions
agree with those archived during evaluation? The second check uses validation examples only.

\paragraph{Same jets, different decisions.}
Only jets with different decisions contribute to the accuracy gap. If $a$ jets are correct
only for M2v3 and $b$ only for the baseline, the accuracy difference is $(a-b)/n$ for $n$
jets. This decomposition shows how often an improvement for one jet accompanies a loss on another.

\results{discordant}{Top test jets. The two middle counts give correct decisions unique
to each model. The last three columns subtract the named prior from M2v3 for accuracy in
percentage points, AUC and raw log loss in nats per jet.}{\footnotesize}

The \repo{src/collider_ml/publication/verification.py}{calculation} uses both stored logits,
assigns ties to signal at the decision boundary and gives tied signal--background pairs half
credit for AUC. Filtered removes repeated constituent sets. Truth also excludes later matches
of signal generator momenta (Section~\ref{sec:truth}). These panels overlap. Differences
persist across both exclusions, but neither addresses selection after test exposure.

\paragraph{CPU validation sample.}
For each model we ran a single batch of equally spaced validation indices, including both
endpoints. We verified input digests, labels, archived files and released weights before
comparison. Earlier files use positional matching. The \repo{reports/reviews/validation-sample-plan.md}{fixed rule}
flags a pair when either raw logit differs from its archived value $\ell$ by more than
$10^{-5}+1.3\times10^{-6}|\ell|$.

\results{cpu_sample}{\repo{results/_validation_sample.json}{Validation predictions}.
Exact requires equality of both logits. Outside counts pairs exceeding tolerance.
Flips count changed classes. The last three columns show maximum absolute differences.
Margin is signal minus background logit. Probability is uncalibrated.}{\footnotesize}

In total, \SampleOutside{} of \SamplePairs{} model--jet pairs exceeded tolerance.
Decisions changed in \SampleChanged{} pairs. The same jets recur across models.
Device and batch composition differed from the historical runs.
\href{https://docs.pytorch.org/docs/2.11/notes/numerical_accuracy.html}{Numerical precision}
can affect this comparison. The \repo{reports/reviews/independent-2026-12-29.md}{sample}
cannot isolate the cause, estimate the frequency of mismatches, or verify tail rankings.
"""


def render(d, *, skip_pdf=False):
    """Render the TeX inputs and optionally compile the downloadable paper."""
    from .overlap_report import manuscript as overlap_loss
    from .paired_readouts import manuscript as paired_readouts
    from .source_report import manuscript as source_check

    metrics(d)
    performance(d)
    appendix(d)
    write(GENERATED / "supplement.tex", "\n".join([
        replay.appendix(d), independent_checks(d["verification"]), followup(d), control_verification(d["controls"]),
    ]))
    sections = [source_check(d["source_overlap"]), overlap_loss(d["overlap_loss"]), input_diagnostics(d),
                simulation_precision(d), probe_definitions(d["probe_check"]), paired_readouts(d)]
    sections.append(fixed_interventions(d["ablations"]["records"]))
    sections.append(rank_report.appendix(d["controls"]["ranks"]))
    sections.append(direct_comparisons(d))
    sections.append(generator_check(d))
    sections.append(blocked_training(d["early"]))
    write(GENERATED / "input_diagnostics.tex", "\n".join(filter(None, sections)))
    if not skip_pdf:
        build_pdf()
