"""Recompute archived measurements without importing any project or model code.

Run with the project's locked NumPy and SciPy. Only the new receipt is writable,
and only when --write is supplied. See reports/reviews/cpu-metrics.md for scope.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.special import expit, log_expit
from scipy.stats import beta, binom, norm, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1] / "results"
QG = "qg_followup/"
TOP = ("M2v3", "M2v2", "B2", "B1", "C2")
FIELDS = ("accuracy", "roc_auc", "nll", "nll_temp_scaled", "r50", "r30",
          "brier", "ece_raw", "ece_temp_scaled")
Z95 = norm.isf(.025)


def read(name):
    """Treat JSON as expected values or fixed settings, never as new predictions."""
    return json.loads((ROOT / (name + ".json")).read_bytes())


def arrays(name):
    """Read data arrays only, without executing checkpoint deserialization."""
    with np.load(ROOT / (name + ".npz"), allow_pickle=False) as archive:
        return dict(archive)


class Audit:
    """Require every requested key and reject missing, extra-dimensional or nonfinite data."""

    def __init__(self):
        self.report = {"checks": {}, "inputs": {}}

    def check(self, group, expected, **actual):
        record = self.report["checks"].setdefault(group, {"values": 0, "max_absolute_error": 0.})
        for field, value in actual.items():
            x, y = np.asarray(expected[field], float), np.asarray(value, float)
            if x.shape != y.shape or not x.size or not np.isfinite([x, y]).all():
                raise ValueError(f"{group} {field}: missing or invalid values")
            np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-12, err_msg=f"{group} {field}")
            record["values"] += x.size
            record["max_absolute_error"] = max(record["max_absolute_error"], float(abs(x-y).max()))


def margin(logits):
    """Convert both coordinates before subtraction so close scores keep their order."""
    if logits.ndim != 2 or logits.shape[1] != 2 or not np.isfinite(logits).all():
        raise ValueError("Expected finite binary logits")
    return np.diff(logits.astype(float), axis=1).ravel()


def rejection(y, z, efficiency):
    """Empirical cutoff with fractional acceptance of tied scores (local ROC rule)."""
    positive = z[y == 1]
    target = len(positive) * efficiency
    boundary = np.partition(-positive, math.ceil(target)-1)[math.ceil(target)-1]
    tied = -z == boundary
    above = -z < boundary
    fraction = (target - y[above].sum()) / y[tied].sum()
    accepted = np.count_nonzero(above & (y == 0)) + fraction * np.count_nonzero(tied & (y == 0))
    return np.count_nonzero(y == 0) / max(.5, accepted)


def loss(y, z):
    """Negative log probability of the true class, stable for extreme logits."""
    return -log_expit(np.where(y == 1, z, -z))


def measures(y, z, temperature=None):
    """Compute AUC by counting pairwise wins and half-ties, without constructing ROC points."""
    if y.ndim != 1 or y.shape != z.shape or not np.isfinite(z).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError("Require finite aligned scores and both binary labels")
    pos, neg = z[y == 1], np.sort(z[y == 0])
    twice_wins = np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")
    correct = ((z >= 0) == y).astype(float)

    def ece(t):
        # Guo et al. Eq. 3, with the local 15 equal-width bins and rightmost edge included.
        confidence = expit(abs(z)/t)
        gaps = np.histogram(confidence, bins=15, range=(0., 1.), weights=confidence-correct)[0]
        return abs(gaps).sum() / len(y)

    result = dict(accuracy=correct.mean(), roc_auc=twice_wins.mean()/(2*len(neg)),
                  nll=loss(y, z).mean(), brier=((expit(z)-y)**2).mean(), ece_raw=ece(1),
                  r30=rejection(y, z, .3), r50=rejection(y, z, .5))
    if temperature is not None:
        if not 0 < temperature < math.inf:
            raise ValueError("Invalid fixed validation temperature")
        result.update(nll_temp_scaled=loss(y, z/temperature).mean(), ece_temp_scaled=ece(temperature))
    return result


def loss_ci(y, d):
    """Estimate uncertainty in a per-row contrast, conditioning on class counts."""
    strata = [d[y == i] for i in (0, 1)]
    if min(map(len, strata)) < 2:
        raise ValueError("Sample variance requires at least two rows per class")
    se = math.hypot(*(len(v)**.5 * v.std(ddof=1) for v in strata)) / len(y)
    return normal(d.mean(), se)


def normal(mean, se):
    """Two-sided normal approximation, with a degenerate case when all changes are zero."""
    return dict(estimate=mean, se=se, ci95=[mean-Z95*se, mean+Z95*se])


def signs(x):
    """Enumerate binomial tail masses for a two-sided sign test, omitting exact ties."""
    n = np.count_nonzero(x)
    minority = min(np.count_nonzero(x < 0), np.count_nonzero(x > 0))
    return min(1., sum(math.comb(n, i) for i in range(minority+1)) * 2.**(1-n))


def interval(point, draws):
    """Keep observed estimates distinct from bootstrap means and percentile limits."""
    low, high = np.percentile(draws, [2.5, 97.5])
    return dict(estimate=point, mean=draws.mean(), std=draws.std(ddof=1),
                ci95_low=low, ci95_high=high)


def benchmarks(a, panels):
    """Validate labels, archive identity, examples, exclusions and point metrics."""
    runs = read("frozen/manifest")
    ids = {next(k for k in runs if k.startswith("t1_"+prefix+"_")): name for prefix, name in
           zip(("m2_c3", "m2_c2", "b2", "b1", "c2", "c1a", "c1b", "m4a"),
               (*TOP, "C1a", "C1b", "M4a"), strict=True)}
    if set(ids) != set(runs):
        raise ValueError("Incomplete frozen run inventory")
    predictions, points = {}, {}
    corrected = read("_score_audit")["runs"]
    for run, name in [*ids.items(), (QG+"assessment", "slim")]:
        record = read(run)
        source = QG+"predictions" if name == "slim" else "frozen/"+run
        data = arrays(source)
        with (ROOT / (source+".npz")).open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if name != "slim" and digest != runs[run]["sha256"]:
            raise ValueError(f"Changed archive {source}")
        a.report["inputs"][source] = digest
        p = panels[record["dataset"]]
        for split in ("val", "test"):
            np.testing.assert_array_equal(data[split+"_targets"], p[split+"_y"])
            if split+"_indices" in data:
                np.testing.assert_array_equal(data[split+"_indices"], np.arange(len(p[split+"_y"])))
        y, v = p["test_y"], p["val_y"]
        z, zv = margin(data["test_logits"]), margin(data["val_logits"])
        t = record["test_metrics"]["val_temperature"]
        predictions[name] = z, zv, t
        values = measures(y, z, t)
        a.check("validation", record["val_metrics"], **measures(v, zv))
        a.check("test", record["test_metrics"], **values)
        points[name] = {"full": values}
        # Feature permutation moves the source mass and flags, never the target labels.
        order = np.arange(len(y))
        if name == "C1b":
            np.random.default_rng(record["config"]["data"]["control_seed"]).shuffle(order)
        for sample in record["samples"]:
            i = sample["index"]
            a.check("examples", sample, true_label=y[i], pred_label=int(z[i] >= 0),
                    multiplicity=min(128, p["test_length"][order[i]]))
            np.testing.assert_allclose(sample["probabilities"], expit(np.array([-z[i], z[i]])),
                                       atol=6e-6, rtol=0)
            np.testing.assert_allclose(sample["jet_mass"], p["test_mass"][order[i]], atol=.006, rtol=0)
        mass_scores(a, record["mass_sculpting"], y, z, p["test_mass"], record["dataset"])
        if name == "C1b":
            mass_scores(a, corrected[run]["mass"], y, z, p["test_mass"][order], record["dataset"])
            a.report["permuted_jsd"] = {
                "historical": record["mass_sculpting"]["qcd_jsd_eps50"],
                "aligned": corrected[run]["mass"]["qcd_jsd_eps50"],
            }
        if name == "slim":
            continue
        keep = p["test_keep"][order]
        filtered = corrected[run]["filtered"]
        points[name]["filtered"] = measures(y[keep], z[keep], filtered["val_temperature"])
        a.check("filtered", filtered, **points[name]["filtered"])
        a.check("full", corrected[run]["full"], **values)
        if record["test_metrics_dedup"]:
            old = ~p["test_train"]
            a.check("original exclusion", record["test_metrics_dedup"], **measures(y[old], z[old], t))
            if name == "C1b":
                fixed = old[order]
                a.check("permuted exclusion", corrected[run]["corrected_train_exclusion"],
                        **measures(y[fixed], z[fixed], t))
    return predictions, points


def mass_scores(a, expected, y, z, mass, dataset):
    """Check mass-window scores and base-two Jensen–Shannon divergence by entropy."""
    lo, hi, upper = (140, 210, 300) if dataset == "top" else (25, 55, 140)
    band = (mass >= lo) & (mass <= hi)
    selected = (y == 0) & (expit(z) >= np.median(expit(z[y == 1])))
    p, q = (np.histogram(mass[m], bins=20, range=(0, upper))[0] + 1e-12
            for m in (selected, y == 0))
    p, q = p/p.sum(), q/q.sum()
    def h(x):
        return -(x * np.log2(x)).sum()
    a.check("mass", expected, qcd_jsd_eps50=h((p+q)/2) - (h(p)+h(q))/2,
            qcd_pass_count_eps50=selected.sum(), mass_window_n_jets=band.sum(),
            mass_window_r50=rejection(y[band], z[band], .5),
            mass_window_r30=rejection(y[band], z[band], .3))
    # U-centred cross-products via row sums. Common normalization cancels in the ratio.
    # See https://dcor.readthedocs.io/en/latest/theory.html
    rows = np.random.default_rng(42).permutation(np.flatnonzero(y == 0))[:50000]
    blocks = []
    for ids in rows.reshape(25, 2000):
        x, m = expit(z[ids]), mass[ids]
        distances = np.stack([pdist(v[:, None], "cityblock") for v in (x, m)])
        sums = np.stack([squareform(d).sum(1) for d in distances])
        total, n = sums.sum(1), len(x)
        gram = (2 * distances @ distances.T - 2 * (sums @ sums.T)/(n-2)
                + np.outer(total, total)/((n-1)*(n-2)))
        blocks.append(gram)

    def correlation(g):
        return math.sqrt(max(0., g[0, 1]) / math.sqrt(g[0, 0] * g[1, 1]))

    pooled = np.sum(blocks, axis=0)
    jackknife = [correlation(pooled-g) for g in blocks]
    a.check("distance correlation", expected, qcd_dcorr=correlation(pooled),
            qcd_dcorr_se=np.std(jackknife)*math.sqrt(len(blocks)-1))


def resampled_row(y, seed):
    """Recreate the first stratified draw, sharing indices only within one panel."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(ids, size=len(ids)) for ids in
                           (np.where(y == 1)[0], np.where(y == 0)[0])])


def tie_sensitivity(a, y, z, draws, historical):
    """Test whether full rather than half credit for tied pairs explains the old AUC."""
    pos, neg = z[y == 1], z[y == 0]
    shared, i, j = np.intersect1d(pos, neg, return_indices=True)
    # This compact calculation requires one row of each class per shared score.
    for data in (pos, neg):
        np.testing.assert_array_equal(np.isin(data, shared).sum(), len(shared))
    rng = np.random.default_rng(42)
    adjusted = draws.copy()
    for b in range(len(draws)):
        # Reconstruct only the extra half-win for each resampled tie.
        p = np.bincount(rng.integers(len(pos), size=len(pos)), minlength=len(pos))[i]
        n = np.bincount(rng.integers(len(neg), size=len(neg)), minlength=len(neg))[j]
        adjusted[b] += (p @ n)/(2*len(pos)*len(neg))
    actual, alt = interval(0., draws), interval(0., adjusted)
    a.check("M2v2 legacy tie sensitivity", historical, **{k: alt[k] for k in historical})
    a.report["M2v2_marginal_auc"] = {
        "cross_class_ties": len(shared), "historical": historical,
        "half_credit": {k: actual[k] for k in historical},
        "full_credit": {k: alt[k] for k in historical},
    }


def top_pairs(a, panel, pred, points):
    """Rebuild paired and marginal summaries from stored draws, including the larger run."""
    report, stored = read("_direct"), arrays("_direct_draws")
    large, precision = arrays("_precision_draws"), read("_precision")
    historical = read("_paired_comparisons")["pairs"]
    if report["fields"] != list(FIELDS) or report["seed"] != 42:
        raise ValueError("Unexpected Top draw arrangement")
    for label, keep in (("full", slice(None)), ("filtered", panel["test_keep"])):
        y = panel["test_y"][keep]
        idx = resampled_row(y, 42)
        draws = {}
        for name in TOP:
            data = stored[label+"_"+name]
            if data.shape != (len(FIELDS), 2000):
                raise ValueError("Missing or incomplete paired draws")
            draws[name] = dict(zip(FIELDS, data, strict=True))
            # The filtered temperature can differ. Recover it as fixed input, never optimize.
            raw = read("_score_audit")["runs"]
            key = next(key for key in raw if key.startswith("t1_"+{
                "M2v3": "m2_c3", "M2v2": "m2_c2", "B1": "b1", "B2": "b2", "C2": "c2"
            }[name]+"_"))
            actual = measures(y[idx], pred[name][0][keep][idx], raw[key][label]["val_temperature"])
            a.check("Top first draw", {k: v[0] for k, v in draws[name].items()}, **actual)
            if label == "full":
                for k, ref in read(key)["bootstrap"]["model_a"].items():
                    if name == "M2v2" and k == "roc_auc":
                        tie_sensitivity(a, y, pred[name][0], draws[name][k], ref)
                        continue
                    stats = interval(points[name][label][k], draws[name][k])
                    a.check("Top marginal", ref, **{s: stats[s] for s in ref})
        for pair in ("M2v3-B2", "M2v3-B1", "M2v3-C2", "M2v3-M2v2", "M2v2-B1", "M2v2-B2", "M2v2-C2"):
            left, right = pair.split("-")
            for k in FIELDS:
                delta = draws[left][k] - draws[right][k]
                stat = interval(points[left][label][k] - points[right][label][k], delta)
                ref = report[label][pair][k]
                a.check("Top paired", ref, **stat)
                if label == "full" and left == "M2v3" and right != "C2" and k in ("accuracy", "roc_auc", "r30", "r50"):
                    prior = next(obj["paired_diff_a_minus_b"][k] for obj in historical.values()
                                 if obj["run_b"].startswith("t1_"+right.lower().replace("m2v2", "m2_c2")+"_"))
                    stat.pop("estimate")
                    a.check("original paired", prior, **stat, p_gt_zero=(delta > 0).mean())
                if k not in ("r50", "r30") or right == "C2":
                    continue
                block = large[label][:, :, :, ("r50", "r30").index(k)]
                wide = block[:, :, ("B2", "B1", "M2v2").index(right)]
                if left == "M2v2":
                    wide = wide - block[:, :, 2]
                limits = np.percentile(wide, [2.5, 97.5])
                a.check("larger paired", ref, larger=limits)
                if left == "M2v3":
                    slices = np.percentile(wide, [2.5, 97.5], axis=1).T
                    mc = []
                    for q in (.025, .975):
                        lo, hi = binom.interval(.95, wide.size, q)
                        mc.append(np.sort(wide.ravel())[[int(lo)-1, int(hi)]])
                    a.check("precision", precision["panels"][label][right][k], pooled=limits,
                            blocks=slices, lower_positive=(slices[:, 0] > 0).sum(), mc=mc)


def source_masks(a, panel, pred):
    """Zero denotes the first occurrence, negative one an unavailable identity."""
    groups = arrays("frozen/top_source_groups")
    y = panel["test_y"]
    keep = np.ones_like(y, bool)
    for name in ("full", "truth", "three", "lead"):
        keep &= groups[name][-len(y):] <= 0
        if name == "full":
            np.testing.assert_array_equal(keep, panel["test_keep"])
        ref = read("_source_overlap")["panels"][name]
        a.check("source counts", ref, class_counts=np.bincount(y[keep]))
        for model in TOP:
            z = pred[model][0][keep]
            vals = measures(y[keep], z)
            a.check("source scores", ref["values"][model], **{k: vals[k] for k in ref["values"][model]})
            if model != "M2v3":
                d = loss(y[keep], pred["M2v3"][0][keep]) - loss(y[keep], z)
                a.check("source paired", ref["paired"][model], **loss_ci(y[keep], d))


def wilson(passed, n):
    """Wilson interval via inversion of the binomial score inequality."""
    f = passed/n
    c = Z95**2/n
    half = (c * (f * (1-f) + c/4))**.5
    return [(f + c/2 + s*half)/(1+c) for s in (-1, 1)]


def generator(a, panel, pred):
    """Separate threshold transfer from ROC points and pair only within a generator."""
    report = read(QG+"generator_slim")["scores"]
    draws = arrays(QG+"generator_slim_draws")
    qg = read(QG+"comparison")["scores"]
    qg_draws = arrays(QG+"draws")
    external = arrays(QG+"herwig_inputs")
    stats, boot, se = {}, {}, {}
    for domain, y, lengths, seed in (("pythia", panel["test_y"], panel["test_length"], 42),
                                    ("herwig", external["labels"], external["length"], 20261224)):
        stats[domain], boot[domain], se[domain] = {}, {}, {}
        idx = resampled_row(y, seed)
        a.check("multiplicity", report[domain], count_auc=measures(y, -np.minimum(lengths.astype(float), 128))["roc_auc"])
        losses = {}
        for name in ("m4a", "slim", "paired"):
            if name == "paired":
                values = {k: stats[domain]["m4a"][k]-stats[domain]["slim"][k] for k in FIELDS}
                samples = {k: boot[domain]["m4a"][k]-boot[domain]["slim"][k] for k in FIELDS}
                losses[name] = losses["m4a"]-losses["slim"]
            else:
                z, zv, t = pred["M4a" if name == "m4a" else "slim"]
                if domain == "herwig":
                    data = arrays(QG+"herwig_"+name)
                    np.testing.assert_array_equal(data["labels"], y)
                    np.testing.assert_array_equal(data["indices"], np.arange(len(y)))
                    z = margin(data["logits"])
                values = measures(y, z, t)
                losses[name] = loss(y, z)
                samples = {k: draws[f"{domain}_{name}_{k}"] for k in FIELDS}
                a.check("generator first draw", {k: s[0] for k, s in samples.items()},
                        **measures(y[idx], z[idx], t))
                v = zv[panel["val_y"] == 1]
                for pct in (50, 30):
                    cut = np.sort(v)[-math.ceil(len(v)*pct/100)]
                    entry = report["cuts"][name][str(pct)]
                    a.check("validation cut", entry, threshold=cut, val_quarks=len(v), val_quark_pass=(v >= cut).sum())
                    for i, key in enumerate(("gluon", "quark")):
                        n, passed = (y == i).sum(), ((y == i) & (z >= cut)).sum()
                        a.check("fixed threshold", entry[domain][key],
                                **{"pass": passed, "n": n, "estimate": passed/n, "ci95": wilson(passed, n)})
            stats[domain][name], boot[domain][name] = values, samples
            ref = report[domain][name]
            a.check("generator estimates", ref["values"], **values)
            ci = loss_ci(y, losses[name])
            se[domain][name] = ci["se"]
            a.check("generator loss", ref["loss"], **ci)
            for k in FIELDS:
                summary = interval(values[k], samples[k])
                a.check("generator bootstrap", ref["intervals"][k], **summary)
                if domain == "pythia" and name == "paired":
                    a.check("QG paired", qg["paired"][k], **summary)
                    a.check("QG paired draws", qg_draws, **{k: samples[k]})
            if domain == "pythia":
                if name == "paired":
                    a.check("QG loss", qg["loss"], **ci)
                else:
                    a.check("QG estimates", qg[name], **values)
    for name in ("m4a", "slim", "paired"):
        change = report["changes"][name]
        for k in FIELDS:
            delta = stats["herwig"][name][k]-stats["pythia"][name][k]
            samples = boot["herwig"][name][k]-boot["pythia"][name][k]
            a.check("generator shift", change["intervals"][k], **interval(delta, samples))
            if k == "nll":
                a.check("shift loss", change["loss"], **normal(delta, math.hypot(*(s[name] for s in se.values()))))
    trajectory, fit = arrays(QG+"trajectory"), read(QG+"fit")
    yv = trajectory["val_y"]
    np.testing.assert_array_equal(yv, panel["val_y"][:len(yv)])
    rows = [measures(yv, margin(x)) for x in trajectory["logits"]]
    aucs = [x["roc_auc"] for x in rows]
    selected = int(np.argmax(aucs))
    a.check("QG selection", fit, validation_aucs=aucs,
            best_step=(1+selected)*fit["config"]["training"]["val_interval_steps"])
    a.check("QG selected metrics", fit["best_metrics"], **rows[selected])


def factorial(a, panel):
    """Reconstruct blocked early-training effects from every final validation margin."""
    data = read("early_top/analysis")
    truth = read("early_top/truth_sensitivity")
    keep = arrays("early_top/truth")["keep"]
    indices = arrays("early_top/inputs")["panel"]
    y = panel["val_y"][indices]
    blocks = {}
    for cell in range(1, 33):
        prefix = f"early_top/cell-{cell:02d}"
        record, raw = read(prefix), arrays(prefix)
        np.testing.assert_array_equal(raw["indices"], indices)
        np.testing.assert_array_equal(raw["targets"], y)
        z = margin(raw["logits"])
        a.check("early scores", record["values"], **{
            k: v for k, v in measures(y, z).items() if k != "brier"
        })
        seed, factors = record["config"]["seed"], record["config"]["factorial"]
        arm = str(factors["coupling"]) + str(factors["pair"])
        current = loss(y, z)
        blocks.setdefault(seed, {})[arm] = current
        # The sensitivity file uses canonical arm order while execution rotates it.
        ref, = (r for r in truth["cells"] if (r["seed"], r["arm"]) == (seed, arm))
        a.check("early truth", ref, full=current.mean(), retained=current[keep].mean())
    # Columns in binary order 00, 01, 10, 11. CP is the unscaled difference of differences.
    matrix = {"C": [-.5, -.5, .5, .5], "P": [-.5, .5, -.5, .5], "CP": [1, -1, -1, 1],
              "C0": [-1, 0, 1, 0], "C1": [0, -1, 0, 1], "P0": [-1, 1, 0, 0],
              "P1": [0, 0, -1, 1], "joint": [-1, 0, 0, 1]}
    if len(blocks) != 8 or any(set(b) != {"00", "01", "10", "11"} for b in blocks.values()):
        raise ValueError("Incomplete factorial design")
    values = np.array([[b[k] for k in sorted(b)] for b in blocks.values()])
    p = {}
    for effect, weights in matrix.items():
        differences = np.einsum("sij,i->sj", values, weights)
        d = differences.mean(1)
        ref = data["contrasts"][effect]
        a.check("early effects", ref, values=d, mean=d.mean(), median=np.median(d), sd=d.std(ddof=1))
        if effect in truth["contrasts"]:
            a.check("early retained effects", truth["contrasts"][effect], full=d,
                    retained=differences[:, keep].mean(1))
        if effect in ("C", "P", "CP"):
            a.check("early jet intervals", ref["jet"], **loss_ci(y, differences.mean(0)))
            p[effect] = signs(d)
            neg, pos = (d < 0).sum(), (d > 0).sum()
            bounds = [beta.ppf(.025, neg, pos+1) if neg else 0.,
                      beta.ppf(.975, neg+1, pos) if pos else 1.]
            a.check("early signs", data["tests"][effect], negative=neg, positive=pos, p_raw=p[effect],
                    probability_ci=bounds)
    adjusted = 0.
    for i, key in enumerate(sorted(p, key=p.get)):
        adjusted = min(1., max(adjusted, p[key]*(len(p)-i)))
        a.check("Holm", data["tests"][key], p_holm=adjusted, reject_null=adjusted <= .05)


def controls(a, panel):
    """Verify selection on A only, then all B states and the selected-minus-final contrast."""
    indices = np.arange(32000)
    heldout = np.flatnonzero(panel["val_keep"][32000:])[:32000]+32000
    files = sorted((ROOT/"controls").glob("validation_*.json"))
    if len(files) != 9:
        raise ValueError("Unexpected control inventory")
    for f in files:
        run = "controls/"+f.stem
        record = read(run)
        first, second = arrays(run+"-selection"), arrays(run+"-assessment")
        for data, rows in ((first, indices), (second, heldout)):
            np.testing.assert_array_equal(data["indices"], rows)
            np.testing.assert_array_equal(data["targets"], panel["val_y"][rows])
        sel, out = record["selection"], record["assessment"]
        states, auc = [], {}
        y, mask = first["targets"], panel["val_keep"][indices]
        for i, step in enumerate(("0", "1000", "2000")):
            z = margin(first["logits"][i])
            row = [measures(y[m], z[m])["roc_auc"] for m in (slice(None), mask)]
            states.append(row)
            a.check("control selection", sel["states"][step], roc_auc=row[0], filtered_auc=row[1])
            b, zb = second["targets"], margin(second["logits"][i])
            stats = measures(b, zb)
            auc[step] = stats["roc_auc"]
            a.check("control assessment", out[step], **{k: stats[k] for k in ("roc_auc","brier","nll","accuracy")},
                    delta_nll_half=stats["nll"]-np.log(2), log_odds_sd=zb.std(),
                    class_one_fraction=(zb >= 0).mean(), mass_spearman=spearmanr(zb, second["mass"]).statistic,
                    initial_spearman=spearmanr(zb, margin(second["logits"][0])).statistic)
        chosen = (1+np.argmax(states[1:], axis=0))*1000
        a.check("control endpoints", sel, selected=chosen[0], filtered_selected=chosen[1])
        a.check("control endpoints", out["selected_minus_final"], estimate=auc[str(chosen[0])]-auc["2000"])


def difference(losses, names, active=()):
    """Successive differences implement inclusion-exclusion for every combination."""
    if not names:
        return losses["+".join(active) or "intact"]
    return (difference(losses, names[1:], active+(names[0],))
            - difference(losses, names[1:], active))


def interventions(a, panels):
    """Compare every validation intervention against the same archived intact rows."""
    for model in ("M2v3", "M2v2", "C1a", "M4a"):
        panel = panels["qg_exp" if model == "M4a" else "top"]
        rows = panel["val_keep"]
        y = panel["val_y"][rows]
        ref = read("ablations/"+model)["scores"]
        losses = {}
        with np.load(ROOT / "ablations" / (model+".npz")) as data:
            baseline = data["intact"]
            original = margin(baseline[rows])
            correct = (original >= 0) == y
            for key, state in ref["states"].items():
                raw = data[key]
                if key in ("last_pair", "last_sv"):
                    np.testing.assert_array_equal(raw, baseline)
                z = margin(raw[rows])
                pred = (z >= 0) == y
                losses[key] = loss(y, z)
                gap = abs(expit(z)-expit(original))
                a.check("ablation", state, nll=losses[key].mean(), accuracy=pred.mean(),
                        roc_auc=measures(y, z)["roc_auc"], same_rows=(raw[rows] == baseline[rows]).all(1).sum(),
                        changed_decisions=(pred != correct).sum(), improved=(pred & ~correct).sum(),
                        harmed=(correct & ~pred).sum(), mean_probability_error=gap.mean(),
                        max_probability_error=gap.max(), above_threshold=(gap > .0001).sum())
                a.check("ablation loss", state["difference"], **loss_ci(y, losses[key]-loss(y, original)))
        for key, estimate in ref["interactions"].items():
            a.check("interactions", estimate, **loss_ci(y, difference(losses, key.split("+"))))


def readouts(a, panels):
    """Verify coefficients of determination without fitting or loading a classifier."""
    obs = arrays("probes/observables")
    for model in (*TOP, "M4a"):
        report = read("probes/"+model)
        task = report["task"]
        preds = arrays("probes/"+model+"-predictions")
        for feature, ref in report["scores"].items():
            target = obs[f"{task}-test-{feature}"]
            keep = panels[task]["test_keep"][:len(target)]
            for mode in ("full", "fixed", "permuted", "constant"):
                if mode == "full" and "full" not in ref:
                    continue
                y = target if mode == "full" else target[keep]
                x = preds[f"{feature}-{mode}"]
                if x.shape != y.shape:
                    raise ValueError(f"{model} {feature} {mode} row mismatch")
                score = 1 - np.mean((x-y)**2) / np.var(y)
                if mode == "full":
                    a.check("full readouts", ref, full=score)
                else:
                    a.check("filtered readouts", ref[mode], estimate=score)


def conditional(a, panels, pred):
    """Reconstruct DeLong placements from midranks and average with fixed positive weights."""
    for task, panel in panels.items():
        report = read("_conditional_auc")[task]
        keep = panel["test_keep"]
        y = panel["test_y"][keep].astype(int)
        mass = panel["test_mass"][keep]
        n = panel["test_length"][keep].clip(max=128)
        models = (*TOP, "C1a") if task == "top" else ("M4a",)
        scores = {name: pred[name][0][keep] for name in models}
        if task == "top":
            scores.update(mass=mass, proximity=-abs(mass-172.5), count=n)
        else:
            scores.update(negative_mass=-mass, negative_count=-n)
        check_strata(a, y, scores, [np.arange(len(y))], report["full"])
        mass_bin = (mass/10).astype(int)
        for key, bins in (("mass", mass_bin), ("multiplicity", n), ("joint", 100*mass_bin+n//5)):
            ref = report[key]
            groups = np.split(np.argsort(bins), np.unique(bins, return_counts=True)[1].cumsum()[:-1])
            accepted = [g for g in groups if np.bincount(y[g], minlength=2).min() >= 50]
            ids = np.concatenate(accepted)
            a.check("conditional support", ref, strata=len(accepted), total_strata=len(groups),
                    included=np.bincount(y[ids]), excluded=np.bincount(y)-np.bincount(y[ids]))
            check_strata(a, y, scores, [ids], ref["pooled"])
            check_strata(a, y, scores, accepted, ref["adjusted"])


def check_strata(a, y, scores, groups, ref):
    """Use matched class-wise placement differences in the variance of a paired contrast."""
    total = sum(y[g].sum() for g in groups)
    estimates = {key: np.zeros(2) for key in ref}
    for g in groups:
        label = y[g]
        positive = label == 1
        weight = positive.sum()/total
        placements = {}
        for name, z in scores.items():
            rank = rankdata(z[g])
            placements[name] = (
                (rank[positive]-rankdata(z[g][positive])) / (~positive).sum(),
                1-(rank[~positive]-rankdata(z[g][~positive])) / positive.sum(),
            )
        if "M2v3" in placements:
            placements["difference"] = tuple(x-y for x, y in zip(placements["M2v3"], placements["B2"], strict=True))
        for key, vector in placements.items():
            estimates[key] += (weight*vector[0].mean(),
                               weight**2 * sum(v.var(ddof=1)/len(v) for v in vector))
    for name, (mean, variance) in estimates.items():
        bounds = normal(mean, math.sqrt(variance))["ci95"] if variance > 0 else None
        a.check("conditional AUC", ref[name], auc=mean, variance=variance)
        if bounds is not None:
            a.check("conditional limits", ref[name], interval=bounds)
        elif ref[name]["interval"] is not None:
            raise ValueError(f"{name} has a spurious nondegenerate interval")


def verify():
    """Check all independent families before recording a successful run."""
    a = Audit()
    panels = {k: arrays("frozen/"+k) for k in ("top", "qg_exp")}
    pred, points = benchmarks(a, panels)
    top_pairs(a, panels["top"], pred, points)
    source_masks(a, panels["top"], pred)
    generator(a, panels["qg_exp"], pred)
    factorial(a, panels["top"])
    controls(a, panels["top"])
    interventions(a, panels)
    readouts(a, panels)
    conditional(a, panels, pred)
    return a.report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update only results/_cpu_metrics.json")
    args = parser.parse_args()
    receipt = json.dumps(verify(), indent=2, allow_nan=False, sort_keys=True)
    if args.write:
        (ROOT / "_cpu_metrics.json").write_text(receipt+"\n", encoding="utf-8", newline="\n")
    print(receipt)
