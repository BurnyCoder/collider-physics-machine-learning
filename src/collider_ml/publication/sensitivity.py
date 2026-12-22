"""Translate the physical-domain and conditional ranking checks into publication evidence."""

import csv
import math
from statistics import NormalDist

from .data import COHORT, DATASETS, RESULTS, read
from .tables import table

BINS = {"mass": "10 GeV", "multiplicity": "Exact count", "joint": "10 GeV × 5 particles"}
LABEL = {
    "mass": "Mass",
    "count": "Count",
    "proximity": "Top mass proximity",
    "negative_mass": "Lower mass",
    "negative_count": "Lower count",
    "difference": "M2v3 − B2",
}
TAGS = {"top": ("M2v3", "B2", "B1", "M2v2", "C2", "C1a"), "qg_exp": ("M4a",)}


def _check_auc(rows, expected):
    """Check signs, intervals and whether a reported result uses an eligible panel."""
    if set(rows) != expected:
        raise ValueError("Incomplete conditional scoring panel")
    for key, result in rows.items():
        auc, variance = result["auc"], result["variance"]
        if not (-(key == "difference") <= auc <= 1 and 0 <= variance < math.inf):
            raise ValueError("AUC or variance outside its domain")
        width = NormalDist().inv_cdf(0.975) * math.sqrt(variance)
        interval = result["interval"]
        if variance > 0:
            if not interval or not all(
                abs(observed - value) < 1e-12
                for observed, value in zip(interval, [auc - width, auc + width], strict=True)
            ):
                raise ValueError("Inconsistent conditional interval")
        elif interval is not None:
            raise ValueError("A zero variance needs an explicit caveat")
    if "difference" in rows:
        signed = rows["M2v3"]["auc"] - rows["B2"]["auc"]
        if abs(signed - rows["difference"]["auc"]) > 1e-12:
            raise ValueError("Reversed Top contrast")


def validate(physical, conditional, splits, audited):
    """Bind the added analyses to the independently verified data and archived scores."""
    for task, models in TAGS.items():
        domain, auc = physical[task], conditional[task]
        for split, metadata in splits[task]["splits"].items():
            stats = domain[split]
            if (
                stats["ordered_p4_sha256"] != metadata["ordered_p4_sha256"]
                or stats["jets"] != sum(metadata["class_counts"])
                or stats["capped"] != metadata["over_128"]
                or stats["different_at_cut"]
                or stats["fallback_with_pairs"] > stats["fallback"]
            ):
                raise ValueError("Wrong particle panel or unresolved cutoff differences")
        total = auc["class_counts"]
        if domain["test"]["max_test_mass_error_gev"] > 1e-8:
            raise ValueError("Inconsistent reconstructed masses")
        for model in models:
            original = audited[COHORT[model][0]]
            if (
                sum(total) != original["filtered_n"]
                or abs(auc["full"][model]["auc"] - original["filtered"]["roc_auc"]) > 1e-12
            ):
                raise ValueError("Conditional panel differs from the original filtered panel")
        references = (
            {"count", "mass", "proximity", "difference"}
            if task == "top" else {"negative_count", "negative_mass"}
        )
        expected = set(models) | references
        _check_auc(auc["full"], expected)
        for group in BINS:
            sub = auc[group]
            if (
                not 0 < sub["strata"] <= sub["total_strata"]
                or min(sub["included"]) < 50 * sub["strata"]
                or min(sub["excluded"]) < 0
                or [x + y for x, y in zip(sub["included"], sub["excluded"], strict=True)] != total
            ):
                raise ValueError("Incomplete common support accounting")
            for kind in ("pooled", "adjusted"):
                _check_auc(sub[kind], expected)
        count = "count" if task == "top" else "negative_count"
        if abs(auc["multiplicity"]["adjusted"][count]["auc"] - 0.5) > 1e-12:
            raise ValueError("Count must tie at fixed multiplicity")


def _mass_check(audited):
    """Refuse to mix a new score panel with an old independent mass check."""
    source = read("_mass_crosscheck")
    if set(source["runs"]) != set(audited):
        raise ValueError("Incomplete independent mass check")
    for run, row in source["runs"].items():
        fields = audited[run]["mass"]
        if set(row["reconstructed"]) != set(fields) or set(row["absolute_errors"]) != set(fields):
            raise ValueError(f"Incomplete mass diagnostics for {run}")
        for key, observed in row["reconstructed"].items():
            expected = fields[key]
            if isinstance(expected, list):
                error = max(abs(a - b) for a, b in zip(expected, observed, strict=True))
            else:
                error = abs(expected - observed)
            if error != row["absolute_errors"][key] or not 0 <= error < 1e-9:
                raise ValueError(f"Unresolved disagreement for {run}.{key}")
        if not (
            0 <= row["passing_outside_bins"] <= row["inclusive_outside_bins"]
            and 0 <= row["realized_signal_efficiency"] <= 1
            and 0 <= row["jsd_no_pseudocount"] <= 1
        ):
            raise ValueError("Impossible histogram diagnostics")
    return source


def verified_inputs(splits, audited):
    """Use only the verified cohort and report the scope of the independent R check."""
    physical, conditional = read("_input_domain"), read("_conditional_auc")
    validate(physical, conditional, splits, audited)
    with (RESULTS / "_auc_crosscheck.tsv").open() as f:
        check = list(csv.DictReader(f, delimiter="\t"))
    if {r["task"] for r in check} != set(TAGS) or len(check) != len(TAGS):
        raise ValueError("Incomplete R cross-check")
    for row in check:
        expected = len(conditional[row["task"]]["full"]) * (1 + 2 * len(BINS))
        if int(row["estimates"]) != expected or any(
            not 0 <= float(row[k]) < 1e-10 for k in ("max_auc", "max_variance")
        ):
            raise ValueError("Unresolved pROC discrepancy")
    return {
        "physical": physical, "conditional": conditional,
        "reference": check, "mass": _mass_check(audited),
    }


def _score(row):
    """Report tie-induced zero variance without suggesting a finite-sample guarantee."""
    if row["interval"] is None:
        return f"{row['auc']:.6f} (zero variance)"
    lo, hi = row["interval"]
    return f"{row['auc']:.6f} [{lo:.6f}, {hi:.6f}]"


def headline(d, prefix):
    """Keep the population change adjacent to the conditional difference."""
    top = d["inputs"]["conditional"]["top"]
    joint = top["joint"]
    n0, n1 = joint["included"]
    m = joint["adjusted"]
    return (
        f"On filtered Top jets, proximity to the reference top mass alone gives AUC {top['full']['proximity']['auc']:.4f}. "
        f"Comparing signal and background within the same 10 GeV mass and five-particle count bins gives "
        f"{m['M2v3']['auc']:.4f} for M2v3 and {m['B2']['auc']:.4f} for B2. "
        f"The paired difference is {_score(m['difference'])} (approximate conditional 95% interval). "
        f"The required class support leaves {n0:,}/{top['class_counts'][0]:,} background and "
        f"{n1:,}/{top['class_counts'][1]:,} signal jets. This post hoc comparison changes the population "
        "and leaves finer variation within bins. It cannot isolate a mechanism. "
        f"[Methods and all strata]({prefix}input-sensitivity.md)"
    )


def physical_text(d):
    """Distinguish the rest-frame domain from the pair-mass identity."""
    tasks = d["inputs"]["physical"]
    rows = [r for s in tasks.values() for r in s.values()]
    fallback = sum(r["fallback"] for r in rows)
    with_pairs = sum(r["fallback_with_pairs"] for r in rows)
    top = tasks["top"]["test"]["pairs"]
    errors = top["absolute_log_errors"]
    return (
        f"Of {sum(r['jets'] for r in rows):,} jets across the six splits, {fallback} triggered "
        f"the identity fallback and {with_pairs} of those had any off-diagonal pair. "
        f"Stored constituents frequently have slightly negative squared mass. On the first "
        f"{top['jets']:,} Top test jets, the FP32 logged pair-mass feature differs from the direct "
        f"four-vector calculation by up to {errors['hard_fp32']['max']:.4g} log units with the "
        f"hard floor and {errors['smooth_fp32']['max']:.4g} with the smooth offset, each relative "
        "to its own regularized reference. This check measures features. Its effect on AUC is unknown."
    )


def domain_tables(d):
    """Preserve all six denominators and the full tail of each precision comparison."""
    rows, totals, errors = [], [], []
    for task, group in d["inputs"]["physical"].items():
        for split, r in group.items():
            label = f"{DATASETS[task]} {split}"
            rows.append([
                label, f"{r['jets']:,}", f"{r['particles']:,}", f"{r['nonpositive_energy']:,}",
                f"{r['spacelike_constituents']:,}", f"{r['jets_with_spacelike']:,}",
                f"{r['large_relative_deficits']:,}", f"{r['min_particle_m2']:.6g}",
            ])
            totals.append([
                label, r["capped"], r["cut_ties"], r["different_at_cut"], r["single_constituent"],
                f"{r['min_jet_m2']:.6g}", r["nonphysical_totals"], r["fallback"],
                r["fallback_with_pairs"], r["speed_cap"],
            ])
        s = group["test"]["pairs"]
        for key, e in s["absolute_log_errors"].items():
            errors.append([
                DATASETS[task], key.replace("_", " "), f"{s['n']:,}", f"{s['negative_direct']:,}",
                f"{s['any_spacelike']:,}",
                *[f"{e[k]:.5g}" for k in ("median", "p99", "max", "max_no_spacelike")],
            ])
    return [
        table(["Split", "Jets", "Particles", "E ≤ 0", "Spacelike", "Jets affected", "Large deficit", "Min p²"], rows),
        table(["Split", "Capped", "Cut ties", "Changed set", "Single", "Min P²", "Invalid total", "Fallback", "With pairs", "Speed cap"], totals),
        table(["Test prefix", "Features", "Pairs", "Direct < 0", "Either p² < 0", "Median", "99th pct.", "Max", "Max if both p² ≥ 0"], errors),
    ]


def ranking_tables(d):
    """Show the same eligible pooled comparator alongside the stratified result."""
    support, tables = [], []
    for task, auc in d["inputs"]["conditional"].items():
        name = DATASETS[task]
        for k, label in BINS.items():
            group = auc[k]
            support.append([
                name, label, f"{group['strata']}/{group['total_strata']}",
                *[f"{v:,}" for v in group["included"] + group["excluded"]],
            ])
        for kind, title in (("pooled", "Pooled AUC on eligible jets"), ("adjusted", "Within-stratum AUC")):
            body = []
            for key, overall in auc["full"].items():
                row = [LABEL.get(key, key)]
                if kind == "pooled":
                    row.append(_score(overall))
                row.extend(_score(auc[b][kind][key]) for b in BINS)
                body.append(row)
            columns = ["Ranking"] + (["All filtered"] if kind == "pooled" else []) + list(BINS.values())
            tables.append(f"### {name} · {title}\n\n" + table(columns, body))
    counts = table(
        ["Task", "Bins", "Kept/total bins", "Kept 0", "Kept 1", "Excluded 0", "Excluded 1"],
        support,
    )
    return counts + "\n\n" + "\n\n".join(tables)


def observed(d):
    """Describe empirical patterns while distinguishing the changed support and score rule."""
    t, q = (d["inputs"]["conditional"][k] for k in ("top", "qg_exp"))
    shared = t["joint"]["pooled"]
    joint = t["joint"]["adjusted"]
    deltas = [t[k]["adjusted"]["difference"]["auc"] for k in BINS]
    return (
        f"On the eligible Top jets pooled across joint bins, M2v3 scores {shared['M2v3']['auc']:.4f} "
        f"and B2 scores {shared['B2']['auc']:.4f}. The signed differences within strata across the three "
        f"bin definitions range from {min(deltas):+.6f} to {max(deltas):+.6f}. "
        f"The failed shuffled-label control also ranks jets within the joint bins "
        f"(C1a AUC {joint['C1a']['auc']:.4f}). Fine variation and other predictive features remain. "
        f"Across the entire filtered QG set, lower constituent count gives {q['full']['negative_count']['auc']:.4f} "
        f"and M4a gives {q['full']['M4a']['auc']:.4f}. At fixed count these become "
        f"{q['multiplicity']['adjusted']['negative_count']['auc']:.4f} and "
        f"{q['multiplicity']['adjusted']['M4a']['auc']:.4f}. "
        "These unfitted scalar rankings cannot replace a matched trained QG baseline."
    )


def mass_check_table(d):
    """Expose the jets that contribute to pass counts but fall outside the plotted range."""
    source = d["inputs"]["mass"]
    checks, rows = source["runs"], []
    for model, (key, _, _) in COHORT.items():
        item = checks[key]
        raw = item["reconstructed"]
        rows.append([
            model, f"{100 * item['realized_signal_efficiency']:.4f}%",
            item["inclusive_outside_bins"], raw["qcd_pass_count_eps50"], item["passing_outside_bins"],
            f"{item['jsd_no_pseudocount']:.6f}",
        ])
    largest = max(max(row["absolute_errors"].values()) for row in checks.values())
    offset = max(
        abs(r["jsd_no_pseudocount"] - r["reconstructed"]["qcd_jsd_eps50"])
        for r in checks.values()
    )
    return (
        f"Across {len(rows)} panels, [dcor](https://dcor.readthedocs.io/en/latest/functions/"
        f"dcor.u_distance_stats_sqr.html) {source['dcor']}, "
        "[SciPy entropy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html) "
        "and a signal order-statistic calculation reproduced the reported mass checks. "
        f"The largest absolute difference across fields was {largest:.3g}. Removing the histogram "
        f"pseudocount changed Jensen–Shannon divergence by at most {offset:.3g} bits. "
        "[Independent calculation](../../scripts/audit_mass.py) · "
        "[All values and errors](../../results/_mass_crosscheck.json)\n\n"
        + table([
            "Model", "Signal kept", "Label zero outside", "Label zero passing",
            "Passing outside", "JSD without offset (bits)",
        ], rows)
    )


def jetclass_source():
    """Limit this statement to the real validation archive and its retained subset."""
    from collider_ml.data.jetclass import FIELDS, PANELS
    from collider_ml.evaluation.metrics import JETCLASS_CLASSES

    r = read("_jetclass_audit")
    archive, layout = PANELS["val"]
    counts = r["class_counts"]
    if (
        r["archive"] != archive or r["source_md5"] != "7235ccb577ed85023ea3ab4d5e6160cf"
        or tuple(counts) != JETCLASS_CLASSES or set(counts.values()) != {layout.per_class * layout.take}
        or r["n_jets"] != layout.size or r["take_per_file"] != layout.take
        or r["files"] != len(counts) * layout.per_class
        or r["source_rows"] != r["files"] * layout.entries or r["n_particles"] < layout.size
        or tuple("part_" + channel for channel in r["channels"]) != FIELDS
        or not 0 <= r["max_tanh_error"] <= 2e-7
    ):
        raise ValueError("Inconsistent JetClass validation record")
    return (
        f"On [the verified archive]({r['record']}), the [source check](../scripts/audit_jetclass.py) "
        f"read labels for {r['source_rows']:,} jets in {r['files']} files. It compared all "
        f"{r['n_particles']:,} particles across {len(r['channels'])} stored channels for "
        f"{r['n_jets']:,} retained jets ({r['take_per_file']:,} per file). Each of "
        f"{', '.join(counts)} contributed {next(iter(counts.values())):,} jets, in that class order. "
        f"The largest absolute deviation in the two tanh channels against float64 was "
        f"{r['max_tanh_error']:.3g}. The fingerprint counts were "
        f"{r['exact_repeated_rows']:,} exact and {r['rounded_repeated_rows']:,} rounded repeats. "
        "[Source record](../results/_jetclass_audit.json) · [Failure tests](../tests/test_jetclass_source.py)"
    )


def generated_sections(d):
    """Return small replaceable blocks for the methods and robustness report."""
    source = d["inputs"]["reference"]
    parts, totals, errors = domain_tables(d)
    tasks = d["inputs"]["physical"]
    mass_errors = [r["test"]["max_test_mass_error_gev"] for r in tasks.values()]
    check = (
        f"[pROC](https://cran.r-project.org/package=pROC) {source[0]['version']} independently "
        f"reproduced {sum(int(r['estimates']) for r in source)} AUC estimates or contrasts and "
        f"their variances. Maximum absolute differences were {max(float(r['max_auc']) for r in source):.3g} "
        f"for the estimates and {max(float(r['max_variance']) for r in source):.3g} for the variances. "
        "[R script](../../scripts/verify_auc.R) · [Verification record](../../results/_auc_crosscheck.tsv)"
    )
    return {
        "domain": physical_text(d) + "\n\n" + parts + "\n\n" + totals
        + f"\n\nThe largest difference from the archived test masses was {max(mass_errors):.4g} GeV.",
        "errors": errors,
        "ranking": observed(d) + "\n\n" + ranking_tables(d),
        "crosscheck": check,
        "mass_check": mass_check_table(d),
    }
