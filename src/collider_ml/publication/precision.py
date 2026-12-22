"""Report stable quantities alongside uncertainty in the simulated interval endpoints."""

import numpy as np

from collider_ml.evaluation.evidence import digest
from collider_ml.evaluation.precision import endpoint_mc

from .data import RESULTS, read
from .tables import table


def verified_precision():
    """Bind the written intervals to the actual paired draws and the design to both references."""
    r = read("_precision")
    path = RESULTS / "_precision_draws.npz"
    if (
        digest(path) != r["draws_sha256"] or r["models"] != ["M2v3", "B2", "B1", "M2v2"]
        or r["metrics"] != ["r50", "r30"] or (r["blocks"], r["length"], r["seed"]) != (50, 2000, 20261222)
    ):
        raise ValueError("Unexpected precision panel, draws or seed")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"full", "filtered"}:
            raise ValueError("Incomplete bootstrap simulation")
        for panel in archive.files:
            draws = archive[panel]
            if draws.shape != (r["blocks"], r["length"], 3, 2) or not np.isfinite(draws).all():
                raise ValueError("Bad bootstrap shape or values")
            for i, key in enumerate(r["models"][1:]):
                for j, metric in enumerate(r["metrics"]):
                    record = r["panels"][panel][key][metric]
                    values = draws[:, :, i, j]
                    p = (0.025, 0.975)
                    blocks = np.quantile(values, p, axis=1).T
                    np.testing.assert_array_equal(blocks, record["blocks"])
                    np.testing.assert_array_equal(np.quantile(values, p), record["pooled"])
                    if (
                        record["lower_positive"] != int((blocks[:, 0] > 0).sum())
                        or record["mc"] != [endpoint_mc(values.ravel(), q) for q in p]
                    ):
                        raise ValueError("Inconsistent simulation error")
    checks = r["power"]["checks"]
    if [(c["pairs"], c["divisor"]) for c in checks] != [(3, 1), (3, 6), (5, 1), (5, 6)]:
        raise ValueError("Incomplete power illustration")
    for row in checks:
        check = row["reference_power"]
        error = abs(check - 0.8) if check is not None else abs(row["right_tail"] - 0.8) + row["left_bound"]
        if not (
            error < 1e-6 and abs(row["r_shift"] - row["required"]) < 1e-8
            and row["target"] == 0.8 and row["alpha"] == 0.05 / row["divisor"]
            and row["minimum_sign_p"] == 2 / 2**row["pairs"]
        ):
            raise ValueError("Power or reference mismatch")
    return r


def _bounds(pair):
    return f"[{pair[0]:+.2f}, {pair[1]:+.2f}]"


def comparisons(d):
    """Report all comparisons on both populations. Never select one endpoint by sign."""
    result = d["precision"]
    rows = []
    for model in result["models"][1:]:
        for panel in ("full", "filtered"):
            for metric in result["metrics"]:
                x = d["pairs"][model][panel][metric]
                s = result["panels"][panel][model][metric]
                rows.append([
                    model, panel, metric.upper(), f"{x['estimate']:+.2f}",
                    _bounds((x["ci95_low"], x["ci95_high"])), _bounds(s["pooled"]),
                    _bounds(s["mc"][0]), _bounds(s["mc"][1]),
                    f"{s['lower_positive']}/{result['blocks']}",
                ])
    return table([
        "Comparator", "Panel", "Metric", "Observed Δ", f"CI, {result['length']:,}",
        f"CI, {result['blocks'] * result['length']:,}", "MC lower", "MC upper", "Lower > 0",
    ], rows)


def design(d):
    """Distinguish a powered-test example from estimating a training variance."""
    source = d["precision"]["power"]
    rows = []
    differences = []
    notes = []
    for c in source["checks"]:
        differences.append(abs(c["required"] - c["r_shift"]))
        rows.append([
            c["pairs"], f"{c['alpha']:.6f}", f"{c['target']:.0%}", f"{c['required']:.4f}",
            f"{c['r_shift']:.4f}", f"{c['minimum_sign_p']:.4f}",
        ])
        if c["reference_power"] is None:
            notes.append(
                f"For {c['pairs']} pairs at level {c['alpha']:.6f}, the two-sided statsmodels "
                f"power was nonfinite. Its upper tail alone was {c['right_tail']:.9f}. "
                f"The lower tail is at most {c['left_bound']:.3g} because the normal numerator "
                "must be negative. Both R and the squared statistic include both tails."
            )
    return "\n\n".join([
        table(["Pairs", "Test size", "Power", "Required absolute δ",
               "R check", "Smallest sign p"], rows),
        f"[R](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/power.t.test.html) "
        f"{source['R']} (strict two-tailed) agrees on the required effect to "
        f"{max(differences):.3g} in absolute value. "
        f"An additional [statsmodels](https://www.statsmodels.org/stable/generated/"
        f"statsmodels.stats.power.TTestPower.power.html) {source['statsmodels']} calculation checks the "
        f"power at those effects. " + " ".join(notes),
    ])


def headline(d):
    """Show both sides of the comparison that motivated the simulation."""
    r = d["precision"]
    results = r["panels"]
    full, filtered = (results[k]["B2"]["r50"] for k in ("full", "filtered"))
    return (
        f"With {r['length'] * r['blocks']:,} paired draws per panel, the M2v3 minus B2 "
        f"R50 interval is {_bounds(full['pooled'])} on the full sample and "
        f"{_bounds(filtered['pooled'])} after filtering. In independent batches of "
        f"{r['length']:,} draws, the respective lower bounds were positive in "
        f"{full['lower_positive']}/{r['blocks']} and {filtered['lower_positive']}/{r['blocks']} "
        "batches. This measures simulation variability on fixed scores. It cannot "
        "resolve uncertainty from the original split, training or adaptive selection."
    )
