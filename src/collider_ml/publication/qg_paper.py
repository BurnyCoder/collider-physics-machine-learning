"""Report both QG decisions with the comparator and generator clearly separated."""

from .qg import LABELS
from .qg_reports import interpretation

REPORT = r"\repo{reports/reviews/qg-comparison.md}{QG follow-up}"


def estimate(row):
    """Report the observed contrast and its percentile limits, in nats."""
    return rf"$ {row['estimate']:+.6f}\;[{row['ci95_low']:+.6f},{row['ci95_high']:+.6f}]$"


def generator_check(d):
    """Distinguish the new comparator, evaluation-only generator shift and input controls."""
    q = d["qg"]
    p, h = (q["sources"][k] for k in ("pythia", "herwig"))
    m = d["runs"]["M4a"]
    lines = [
        r"\clearpage\section{Same-width QG baseline and generator dependence}\label{sec:qgshift}",
        r"\paragraph{Two different comparisons.}",
        r"We specified a \repo{reports/reviews/qg-comparison-plan.md}{new fit} after observing M4a on Pythia "
        r"and the interrupted B5a validation history. Reusing the B5a settings with a fresh start matches the "
        r"widths, regularization, optimizer recipe and update budget of M4a. Slim omits both added pathways. "
        r"The models can differ in capacity, compute, historical tuning, optimization noise and code. "
        r"The primary contrast is raw mean test loss, M4a minus slim. Negative favors M4a.",
        r"We separately specified an \repo{reports/reviews/generator-plan.md}{external assessment} before "
        r"accessing the Herwig jet files. Changing the evaluation generator while fixing the classifier "
        r"differs from varying the training generator \citep{aguilar2022taming}. "
        r"Following the generator comparison of \citet{butter2022resilience}, we predict that M4a's "
        r"raw loss increases on Herwig. This is a new prediction about our fit.",
        r"\paragraph{Provenance.}",
        r"We use the light-flavor samples from \href{https://doi.org/10.5281/zenodo.3164691}{Pythia 8.226} "
        r"and \href{https://doi.org/10.5281/zenodo.3066475}{Herwig 7.1.4}. These records assign classes "
        r"by the hard-process parton recoiling against $Z(\nu\bar\nu)$. Other definitions of jet "
        r"flavor are possible \citep{gras2017systematics}. "
        r"The records specify 14 TeV, anti-$k_t$ radius 0.4, $500\le p_T\le550$ GeV and $|y|<1.7$. "
        rf"Combining files 18 and 19 gives {p['raw']:,} Pythia and {h['raw']:,} Herwig test jets. "
        rf"Our massless reconstruction gives {p['outside_y']} and {h['outside_y']} jets at or beyond this "
        rf"rapidity boundary. We impose no additional cuts. The cap affects {p['above_cap']} and "
        rf"{h['above_cap']} jets, respectively. All {h['n']:,} Herwig jets passed the "
        r"\repo{results/qg_followup/herwig_inputs.json}{duplicate checks} against Pythia and one another. "
        r"Event-level independence remains unverified.",
        r"\plot{qg_counts}{Class-conditional multiplicity before capping. Ranks use negative count "
        r"capped at 128. A predictive feature shifts between simulations. This comparison cannot "
        r"establish which features drive network performance.}{qgCounts}",
        r"\paragraph{Analysis.}",
        r"Models share bootstrap draws within a simulation. Between simulations we subtract independent "
        r"stratified replicates. The difference of gaps is "
        r"$(L_{\rm M4a}-L_{\rm slim})_{\rm Herwig}-(L_{\rm M4a}-L_{\rm slim})_{\rm Pythia}$. "
        r"We cross-check by adding independent variance estimates from class-stratified loss differences. "
        r"Pointwise intervals condition on the trained checkpoints, temperatures and simulation samples. "
        r"See the " + REPORT + " for sources, masks, design and limitations.",
    ]
    r = q["recovery"]
    lines.append(
        rf"\paragraph{{Interruption.}} Before the first checkpoint, an app restart stopped training. "
        rf"The \repo{{reports/reviews/qg-precheckpoint.md}}{{replayed prefix}} matched {r['rows']} "
        rf"logged updates through step {r['last']:,} at stored precision. We count the initialization once. "
        rf"The interrupted prefix took at least {r['interrupted_seconds']:.2f} additional seconds."
    )
    if "fit" not in q:
        lines.append(r"\par\textbf{Status.} Training has begun. Selection and external predictions are pending.")
        return "\n".join(lines)
    f = q["fit"]
    lines += [
        r"\clearpage\subsection{Training and validation on Pythia}",
        rf"The fresh slim model had {f['params']:,} parameters, versus {m['params']:,} for M4a. "
        rf"The \repo{{results/qg_followup/fit.json}}{{training record}} gives {f['epochs']} complete passes "
        rf"and {f['total_steps']:,} updates in {f['elapsed_sec']/3600:.2f} recorded hours. The first "
        rf"maximum on the {f['prefix']:,}-jet validation prefix was AUC {max(f['validation_aucs']):.6f} "
        rf"at step {f['best_step']:,}. Only this selection can enter the follow-up test.",
        r"\plot{qg_fit}{Training losses are sampled optimizer steps. Validation uses the same prefix at "
        r"every check. The original B5a trajectory ends at its last validation.}{qgFit}",
    ]
    if "comparison" not in q:
        lines.append(r"\par\textbf{Status.} Test and external assessments are pending.")
    else:
        lines += comparison(q)
    return "\n".join(lines)


def comparison(q):
    from .manuscript import tabular

    c, t = q["comparison"], q["transfer"]
    metrics = [("Pythia", k, c[k]) for k in ("m4a", "slim")]
    if t:
        metrics += [("Herwig", k, t["herwig"][k]["values"]) for k in q["receipts"]]
    tabular(
        "qg_models", "llrrrrrr",
        ["Generator", "Model", "Acc.", "AUC", "NLL", r"NLL$(T)$", r"$R_{50}$", r"$R_{30}$"],
        [[name, LABELS[k], f"{r['accuracy']:.5f}", f"{r['roc_auc']:.6f}", f"{r['nll']:.6f}",
          f"{r['nll_temp_scaled']:.6f}", f"{r['r50']:.2f}", f"{r['r30']:.2f}"] for name, k, r in metrics],
    )
    gap = c["paired"]["nll"]
    lines = [
        r"\results{qg_models}{Fixed QG classifiers. Temperatures come only from the original full Pythia "
        r"validation split. Rejections are interpolated within each test sample.}{\footnotesize}",
        r"\paragraph{Observed difference on Pythia.}",
        rf"The raw loss gap was {estimate(gap)}. {interpretation(gap)} "
        rf"The analytic paired standard error was {c['loss']['se']:.6f}. "
        rf"Only M4a was correct on {c['m4a_only_correct']:,} cases and only slim on {c['slim_only_correct']:,}. "
        rf"Brackets use the {c['draws']:,} paired bootstrap replicates, seed {c['seed']}. "
        rf"The loss gap was \({c['classes']['gluon']['loss_delta']:+.6f}\) for gluons and "
        rf"\({c['classes']['quark']['loss_delta']:+.6f}\) for quarks, with equal class weights. "
        r"Secondary differences and examples appear in the " + REPORT + ".",
        r"This comparison uses one fit per architecture and a test set that was previously visible. "
        r"It cannot isolate one architectural change or establish repeatability over training seeds.",
    ]
    if not t:
        lines.append(r"\par External evaluation is pending.")
        return lines
    shift = t["changes"]["m4a"]["intervals"]["nll"]
    rows = []
    for key in q["receipts"]:
        for rate in ("50", "30"):
            cut = t["cuts"][key][rate]
            rows.append([
                LABELS[key], rate+r"\%", f"{cut['threshold']:.5f}",
                *[f"{100*cut[g][label]['estimate']:.3f}" for g in ("pythia", "herwig")
                  for label in ("quark", "gluon")],
            ])
    tabular(
        "qg_cuts", "lrrrrrr",
        ["Model", "Target", "Cut", "Pythia $q$", "Pythia $g$", "Herwig $q$", "Herwig $g$"], rows,
    )
    lines += [
        r"\clearpage\subsection{Changing the evaluation simulation}",
        rf"Both M4a logits matched on all {q['receipts']['m4a']['replayed']:,} Pythia validation and "
        rf"test jets in the weight replay. Its change in raw loss was {estimate(shift)}. "
        + interpretation(shift, True),
    ]
    if "slim" in q["receipts"]:
        lines += [
            rf"The slim replay matched both logits on {q['receipts']['slim']['replayed']:,} Pythia rows. "
            rf"Its loss change was {estimate(t['changes']['slim']['intervals']['nll'])}. "
            rf"On Herwig, M4a minus slim gave {estimate(t['herwig']['paired']['intervals']['nll'])}. "
            rf"The difference of gaps was {estimate(t['changes']['paired']['intervals']['nll'])}.",
        ]
    else:
        lines.append("The external slim assessment is pending.")
    lines += [
        r"\plot{qg_transfer}{Loss and efficiencies under simulation shift. Intervals condition on the "
        r"fitted models and the indicated validation cuts. Some intervals may be smaller than the markers.}{qgShift}",
        r"\results{qg_cuts}{Percent passing by generator and class. Set the logit difference cut at "
        r"descending rank $\lceil e n_q\rceil$ on Pythia validation quarks for target $e$. Include all "
        r"ties at the threshold. Calculations use unrounded cuts.}{\footnotesize}",
        r"Temperatures stay fixed. Rejection is recomputed on each test ROC at the target efficiency. "
        r"In contrast, the passing rates and Wilson intervals use unchanged Pythia validation cuts. "
        r"Class counts, calibration, paired intervals and examples are in the " + REPORT + ". "
        r"These results test a simulation change. They cannot isolate shower or hadronization effects "
        r"or estimate an uncertainty for detector data.",
    ]
    return lines
