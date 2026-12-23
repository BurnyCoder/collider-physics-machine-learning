"""Shared numeric formatting for the manuscript, site, cards and reports."""

from .data import DATASETS, HUB, METRICS


def table(head, rows) -> str:
    """Render a plain, accessible Markdown table. The first column identifies the row."""

    def line(cells):
        cells = list(cells)
        if len(cells) != len(head):
            raise ValueError(f"Wrong column count for {head}")
        return "| " + " | ".join(str(x) for x in cells) + " |"

    return "\n".join([line(head), line(["---"] + ["---:"] * (len(head) - 1)), *map(line, rows)])


def number(value: float, key: str, signed=False) -> str:
    """Report proportions as fractions unless a column explicitly requests percent."""
    precision = 2 if key in ("r50", "r30") else 6
    return format(value, f"{'+' if signed else ''}.{precision}f")


def interval(ci, key, *, signed=False, estimate=True):
    """Use the plug-in estimate. Bootstrap means are available separately in the audit."""
    point = number(ci["estimate"], key, signed) + " " if estimate else ""
    return point + f"[{number(ci['ci95_low'], key, signed)}, {number(ci['ci95_high'], key, signed)}]"


def overview(study, prefix="", *, credit=False):
    """Keep local test rows independent of the literature table."""
    rows = []
    for key, r in study["runs"].items():
        m = r["full"]
        rows.append(
            [
                f"[{key}]({prefix}results/{r['id']}.json)",
                DATASETS[r["dataset"]],
                _method(key) if credit else r["label"],
                f"{r['params']:,}",
                f"{m['accuracy']:.3%}",
                f"{m['roc_auc']:.6f}",
                f"{m['nll']:.6f}",
                f"{m['nll_temp_scaled']:.6f}",
                f"{m['r50']:.2f}",
                f"{m['r30']:.2f}",
            ]
        )
    if credit:
        # The follow-up tests the same rows, unlike the independent reference papers.
        from .attribution import SLIM

        q = study["qg"]
        if "comparison" in q:
            c, p = q["comparison"], q["comparison"]["slim"]
            if c["n"] != study["runs"]["M4a"]["full_n"]:
                raise ValueError("QG test sizes differ")
            rows.append([
                f"[{SLIM}]({prefix}results/qg_followup/comparison.json)", DATASETS["qg_exp"],
                "Petitjean et al. · follow-up with particle ID", f"{q['fit']['params']:,}",
                f"{p['accuracy']:.3%}", f"{p['roc_auc']:.6f}", f"{p['nll']:.6f}",
                f"{p['nll_temp_scaled']:.6f}", f"{p['r50']:.2f}", f"{p['r30']:.2f}",
            ])
        else:
            rows.append([SLIM, DATASETS["qg_exp"], "Petitjean et al. · test pending", *(["—"]*7)])
        rows.append([
            f"[Fewer particles]({prefix}reports/reviews/input-sensitivity.md)",
            DATASETS["qg_exp"], "Our untrained reference", "—", "—",
            f"{q['sources']['pythia']['count_auc']:.6f}", "—", "—", "—", "—",
        ])
    if credit:
        # A combined label keeps the rightmost rejection column in GitHub's README frame.
        rows = [[f"**{task}** · {run}<br>{method}", *points] for run, task, method, *points in rows]
    return table(
        [
            *(["Task, run and method"] if credit else ["Run", "Task", "Method"]),
            "Params",
            "Accuracy ↑",
            "AUC ↑",
            "NLL ↓",
            "NLL(T) ↓",
            "R50 ↑",
            "R30 ↑",
        ],
        rows,
    )


def _method(key):
    """Keep the upstream model distinct from the local training recipe or intervention."""
    return {
        "M2v3": "Our coupled gates + smooth rest-frame pair bias",
        "B2": "Petitjean et al. · L-GATr-slim with our width change",
        "B1": "Petitjean et al. · L-GATr-slim, original width",
        "M2v2": "Our earlier coupled gates + hard pair floor",
        "C2": "Komiske et al. · PFN with our detector inputs",
        "C1a": "Our shuffled training labels",
        "C1b": "Our permutation of M2v2 inputs",
        "M4a": "Our coupled gates + smooth pair bias, with particle ID",
    }[key]


def paired(study, *, compact=False):
    """Always show both rejection endpoints and the unadjusted primary log loss."""
    keys = ["nll", "roc_auc", "r50", "r30"] if compact else list(METRICS)
    return table(
        ["M2v3 minus", "Sample", *(METRICS[k] for k in keys)],
        (
            [name, panel, *(interval(values[panel][m], m, signed=True) for m in keys)]
            for name, values in study["pairs"].items()
            for panel in ["full", "filtered"]
            if not compact or name == "B2"
        ),
    )


def single(r):
    """Separate the two exclusion policies and avoid implying uncomputed uncertainty."""
    rows = []
    for key in (*METRICS, "brier", "ece_raw", "val_temperature", "ece_temp_scaled"):
        label = METRICS.get(
            key,
            {
                "brier": "Brier",
                "ece_raw": "ECE",
                "val_temperature": "T",
                "ece_temp_scaled": "ECE(T)",
            }.get(key),
        )
        ci = r["full_intervals"].get(key)
        filtered = r.get("filtered_intervals", {}).get(key)
        rows.append(
            [
                label,
                number(r["full"][key], key),
                interval(ci, key, estimate=False) if ci else "—",
                number(r["train_excluded"][key], key) if r["train_excluded"] else "—",
                number(r["filtered"][key], key),
                interval(filtered, key, estimate=False) if filtered else "—",
            ]
        )
    return table(
        ["Metric", "Full", "Full 95% CI", "Exclude train", "Filtered", "Filtered 95% CI"], rows
    )


def diagnostics(study, *, followup=False):
    """The C1b negative-label group is a mixture and cannot characterize QCD."""
    rows = []
    runs = dict(study["runs"])
    if followup and "comparison" in study["qg"]:
        from .attribution import SLIM

        c = study["qg"]["comparison"]
        runs[SLIM + " · QG"] = {"full": c["slim"], "mass": c["slim_mass"]}
    for key, r in runs.items():
        m, p = r["mass"], r["full"]
        valid = key != "C1b"
        rows.append(
            [
                key,
                f"{p['brier']:.5f}",
                f"{p['val_temperature']:.5f}",
                f"{p['ece_raw']:.5f}",
                f"{p['ece_temp_scaled']:.5f}",
                f"{m['qcd_dcorr']:.4f} ± {m['qcd_dcorr_se']:.4f}" if valid else "—",
                f"{m['qcd_jsd_eps50']:.4f}" if valid else "—",
                f"{m['mass_window_r50']:.2f}" if valid else "—",
                f"{m['mass_window_r30']:.2f}" if valid else "—",
            ]
        )
    return table(
        ["Run", "Brier ↓", "T", "ECE ↓", "ECE(T) ↓", "dCor ± SE ↓", "JSD ↓",
         "Window R50 ↑", "Window R30 ↑"], rows
    )


def literature(study, *, compare_local=False):
    """Retain the reported spread convention of each paper and link its actual table."""
    from .attribution import CREDIT, published_comparison

    def ref(paper, which):
        return f"[{paper} T{which}](https://arxiv.org/pdf/{paper})"

    rows = []
    for r in study["references"]:
        links = [ref(r["arxiv"], r["table"])]
        links.extend(ref(*part.split("#")) for part in r["size_or_other_source"].split())
        printed = []
        key = "M2v3" if r["dataset"] == "top" else "M4a"
        for field in ("accuracy", "roc_auc", "r50", "r30"):
            quoted = f"{r[field]:g}"
            if field+"_err" in r:
                quoted += f" ± {r[field+'_err']}"
            if compare_local:
                # Accuracy is a fraction in the source tables. Retain the same unit on both sides.
                a = study["runs"][key]["full"][field]
                local = number(a, field)
                if a > r[field]:
                    local = f"**{local}**"
                elif a < r[field]:
                    quoted = f"**{quoted}**"
                quoted = local + " vs " + quoted
            printed.append(quoted)
        credit = "`" + r["name"] + "` · " + CREDIT[r["name"]]
        sources = " · ".join(links)
        if compare_local:
            rows.append([
                DATASETS[r["dataset"]], credit+"<br>"+sources, published_comparison(study, r),
                f"{r['training']}<br>{r['size']}", *printed,
            ])
        else:
            rows.append([DATASETS[r["dataset"]], credit, r["training"], r["size"], *printed, sources])
    if compare_local:
        return table(["Task", "Published method, credit and tables", "Our point vs paper",
                      "Training and size", "Acc.", "AUC", "R50", "R30"], rows)
    return table(
        ["Task", "Published method & credit", "Training", "Size", "Acc.", "AUC", "R50", "R30", "Tables"],
        rows,
    )


def resources(study, prefix=""):
    """Separate process allocation from allocator reservation and machine-level telemetry."""
    rows = []
    for key, record in study["logs"].items():
        r = study["runs"].get(key)
        model = record.get("release")
        rows.append(
            [
                f"[{key}]({HUB}{model['repo']})" if model else key,
                f"{record['best_step']:,}",
                f"{record['latest_step']:,}",
                f"{record['last_log_step']:,}",
                ", ".join(f"{x:,}" for x in record["resumed_at"]) or "—",
                f"{r['seconds'] / 3600:.3f}" if r else "—",
                f"{record['peak_allocated_gib']:.3f}",
                f"{record['max_sampled_reserved_gib']:.3f}",
                f"{record['mean_sampled_cpu_percent']:.1f}",
                f"{record['max_sampled_system_ram_gib']:.2f}",
            ]
        )
    return table(
        [
            "Fit",
            "Best",
            "Saved",
            "Last log",
            "Resumes",
            "Hours",
            "GPU alloc.",
            "GPU reserved",
            "CPU %",
            "RAM",
        ],
        rows,
    ) + (
        f"\n\n[Telemetry]({prefix}results/_provenance.json) from local runs. Hours are reported elapsed "
        "training time, including validation where timed. Dashes indicate no recorded value or no "
        "restart. Memory in GiB shows peak PyTorch allocation, maximum sampled GPU reservation and "
        "maximum sampled system RAM. CPU is the mean of system samples. These are neither total GPU "
        "usage nor dedicated process CPU/RAM. C1b reused M2v2. M1 and B5a are paused. No cloud "
        "training charge was reported. The original logs lack electricity, energy, GPU utilization "
        "and total search cost measurements."
    )


def splits(study):
    """Counts of rows can overlap between the three exclusion criteria."""
    rows = []
    for k, s in study["splits"].items():
        e = s["rounded"]
        for part in ("train", "val", "test"):
            a = s["splits"][part]
            rows.append(
                [
                    DATASETS[k],
                    part,
                    *[f"{i:,}" for i in a["class_counts"]],
                    f"{a['over_128']:,}",
                    f"{e[part + '_repeats']:,}",
                    f"{e['train_' + part]:,}" if part != "train" else "—",
                    f"{e['val_test']:,}" if part == "test" else "—",
                    f"{e[part + '_retained']:,}",
                ]
            )
    return table(
        [
            "Task",
            "Split",
            "Class 0",
            "Class 1",
            "Over cap",
            "Repeat rows",
            "In train",
            "In val",
            "Retained",
        ],
        rows,
    )


def examples(study, *, highlight=False):
    """Compare only genuine identical Top inputs. C1b permutes sources."""
    keys = ["M2v3", "B2", "B1", "M2v2", "C2", "C1a"]
    runs = study["runs"]
    rows = []
    for i, sample in enumerate(runs["M2v3"]["samples"]):
        scores = []
        for key in keys:
            other = runs[key]["samples"][i]
            if any(sample[f] != other[f] for f in ("index", "true_label", "constituents")):
                raise ValueError("Mismatched example jets")
            scores.append(other["probabilities"][1])
        closer = (max if sample["true_label"] else min)(scores[:-1])
        printed = [
            f"**{p:.4f}**" if highlight and p == closer and k != "C1a" else f"{p:.4f}"
            for k, p in zip(keys, scores, strict=True)
        ]
        rows.append(
            [
                sample["index"],
                sample["true_name"],
                sample["multiplicity"],
                sample["jet_pt"],
                sample["jet_mass"],
                *printed,
            ]
        )
    return table(["Test row", "Truth", "N", "pT (GeV)", "Mass (GeV)", *keys], rows)


def boosts(r):
    """Do not infer flip counts from aggregate accuracy differences."""
    return table(
        [
            "References",
            "γ",
            "Mean rel.",
            "Max rel.",
            "Mean abs Δp",
            "Max abs Δp",
            "Max abs Δlog odds",
            "AUC",
            "Accuracy",
            "R50",
        ],
        (
            [
                kind.replace("_spurions", ""),
                g.removeprefix("gamma_"),
                *(
                    f"{v[name]:.6g}" if name in v else "—"
                    for name in [
                        "rel_logit_err_mean",
                        "rel_logit_err_max",
                        "abs_prob_err_mean",
                        "abs_prob_err_max",
                        "abs_log_odds_err_max",
                        "roc_auc",
                        "accuracy",
                        "r50",
                    ]
                ),
            ]
            for kind, sweep in r["boost"].items()
            for g, v in sweep.items()
        ),
    )


def probe_table(r):
    """Both scalar and full probe tables can refer to the same pooled representation."""
    return table(
        ["Observable", "Val rows", "Test rows", "R²", "Ridge α", "Scalar R²"],
        (
            [
                key,
                p["n_val"],
                p["n_test"],
                f"{p['r2']:.6f}",
                f"{p['best_alpha']:.5g}",
                f"{r['scalar_probes'][key]['r2']:.6f}"
                if key in (r["scalar_probes"] or {})
                else "—",
            ]
            for key, p in r["probes"].items()
        ),
    )
