"""Verify the completed two-generator comparison from frozen logits on CPU.

Independent of the study's metric, resampling, cut selection and reporting code.
See reports/reviews/generator-plan.md and reports/reviews/paired-diagnostics-plan.md.
"""

import json
import logging
from math import hypot, sqrt
from pathlib import Path
from statistics import NormalDist, quantiles

import numpy as np
from scipy.special import log_softmax, softmax
from scipy.stats import sem
from sklearn.metrics import auc, roc_auc_score, roc_curve

RESULTS = Path(__file__).resolve().parents[1] / "results"
QG = RESULTS / "qg_followup"
SEEDS = {"pythia": 42, "herwig": 20261224}
METHODS = ("m4a", "slim")
CLASSES = ("gluon", "quark")
Z = NormalDist().inv_cdf(.975)


def compare(actual, expected):
    """Allow only numerical summation and interpolation error."""
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12, equal_nan=False)


def odds(logits):
    """Read both columns before subtraction to retain the recorded precision."""
    return np.diff(logits.astype(np.float64), axis=1).squeeze(axis=1)


def losses(y, z):
    # Stable even for saturated probabilities. https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_softmax.html
    return -log_softmax(np.column_stack((np.zeros_like(z), z)), axis=1)[np.arange(len(y)), y]


def score(y, z, temperature):
    """Re-sort the actual sampled jets, including repeats. Keep every ROC threshold."""
    # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html
    fpr, tpr, _ = roc_curve(y, z, drop_intermediate=False)
    m = np.count_nonzero(y == 0)
    correct = (z >= 0) == y
    result = {"accuracy": correct.mean(), "roc_auc": auc(fpr, tpr)}
    for rate in (30, 50):
        # The first point reaching the target takes precedence on horizontal ties.
        j = np.argmax(tpr >= rate / 100)
        fp = np.interp(rate / 100, tpr[j-1:j+1], fpr[j-1:j+1]) * m
        result[f"r{rate}"] = m / max(.5, fp)

    for suffix, scale in (("raw", 1.), ("temp_scaled", temperature)):
        p = softmax(np.stack((np.zeros_like(z), z / scale)), axis=0)
        confidence = p.max(axis=0)
        # https://numpy.org/doc/stable/reference/generated/numpy.histogram.html
        bins, _ = np.histogram(confidence, bins=15, range=(0., 1.), weights=confidence-correct)
        result["ece_" + suffix] = np.abs(bins).sum() / len(y)
        if suffix == "raw":
            result["brier"] = np.mean((y-p[1])**2)
            result["nll"] = losses(y, z).mean()
        else:
            result["nll_temp_scaled"] = losses(y, z / scale).mean()
    return result


def threshold(y, z, percent):
    """Left empirical quantile of the negated signal scores, including all ties."""
    # https://numpy.org/doc/stable/reference/generated/numpy.quantile.html
    return -np.quantile(-z[y == 1], percent / 100, method="inverted_cdf")


def check_cuts(val, panels, cuts, model):
    """Reapply each numerical Pythia threshold unchanged to every test sample."""
    y, validation_logits = val
    z = odds(validation_logits[model])
    for rate in (30, 50):
        c = threshold(y, z, rate)
        row = cuts[model][str(rate)]
        np.testing.assert_equal([c, (z[y == 1] >= c).sum(), y.sum()],
                                [row["threshold"], row["val_quark_pass"], row["val_quarks"]])
        for name, (labels, _, scores) in panels.items():
            decision = odds(scores[model]) >= c
            for i, label in enumerate(CLASSES):
                output = row[name][label]
                hits = decision[labels == i]
                n, k = len(hits), hits.sum()
                np.testing.assert_equal([k, n], [output["pass"], output["n"]])
                # Wilson score interval. https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm
                center = (k + Z**2/2)/(n + Z**2)
                width = Z*sqrt(k*(1-k/n) + Z**2/4)/(n + Z**2)
                compare([k/n, center-width, center+width], [output["estimate"], *output["ci95"]])


def resamples(y, models, temperatures, seed, repeats):
    """Draw integer positions by class. Give both classifiers the exact same row vector."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == k) for k in (1, 0)]
    samples = {k: [] for k in METHODS}
    for i in range(repeats):
        ids = np.concatenate([g[rng.integers(len(g), size=len(g))] for g in groups])
        for k in METHODS:
            samples[k].append(score(y[ids], models[k][ids], temperatures[k]))
        if (i+1) % 100 == 0:
            logging.info("Stream %d rescored %d/%d resamples", seed, i+1, repeats)
    return {k: {m: np.array([r[m] for r in rows]) for m in rows[0]} for k, rows in samples.items()}


def difference(a, b):
    """Subtract corresponding scalar scores or identically numbered draws."""
    return {m: a[m] - b[m] for m in a}


def check_limits(record, estimate, draws, error):
    """Check all columns, including bootstrap variation and the analytic loss interval."""
    x = estimate["nll"]
    r = record["loss"]
    compare([x, error, x-Z*error, x+Z*error], [r["estimate"], r["se"], *r["ci95"]])
    for metric, sample in draws.items():
        cuts = quantiles(sample, n=40, method="inclusive")
        row = record["intervals"][metric]
        compare([estimate[metric], sample.mean(), sample.std(ddof=1), cuts[0], cuts[-1]],
                [row[k] for k in ("estimate", "mean", "std", "ci95_low", "ci95_high")])


def check(validation, panels, temperatures, report, vectors, repeats=2000):
    """Pair models by jet, then combine independent samples only by differences in summaries."""
    np.testing.assert_equal(report["seeds"], SEEDS)
    np.testing.assert_equal(report["repeats"], repeats)
    for k in METHODS:
        check_cuts(validation, panels, report["cuts"], k)
    results = {}
    for domain, seed in SEEDS.items():
        y, lengths, raw = panels[domain]
        y = y.astype(np.int64)
        compare(roc_auc_score(y, -lengths.astype(int).clip(max=128)), report[domain]["count_auc"])
        z = {k: odds(raw[k]) for k in METHODS}
        means = {k: score(y, z[k], temperatures[k]) for k in METHODS}
        draws = resamples(y, z, temperatures, seed, repeats)
        terms = {k: losses(y, z[k]) for k in METHODS}
        means["paired"] = difference(means["m4a"], means["slim"])
        draws["paired"] = difference(draws["m4a"], draws["slim"])
        terms["paired"] = terms["m4a"] - terms["slim"]
        for k in means:
            row = report[domain][k]
            for metric, values in draws[k].items():
                compare(means[k][metric], row["values"][metric])
                if k != "paired":
                    compare(values, vectors[f"{domain}_{k}_{metric}"])
            # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.sem.html
            error = 0.
            for i, label in enumerate(CLASSES):
                part = terms[k][y == i]
                compare(part.mean(), row["class_loss"][label])
                error = hypot(error, sem(part) * len(part)/len(y))
            check_limits(row, means[k], draws[k], error)
            results[domain, k] = means[k], draws[k], error
    for k in (*METHODS, "paired"):
        h, dh, eh = results["herwig", k]
        p, dp, ep = results["pythia", k]
        check_limits(report["changes"][k], difference(h, p), difference(dh, dp), hypot(eh, ep))


def main():
    """Read the public files directly. The publisher separately checks byte provenance."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    run = "t1_m4a_qg_exp_muon_reg_s42"
    record = json.loads((QG/"generator_slim.json").read_bytes())["scores"]
    temperature = {
        tag: json.loads(path.read_bytes())["test_metrics"]["val_temperature"]
        for tag, path in zip(METHODS, (RESULTS/f"{run}.json", QG/"assessment.json"), strict=True)
    }
    validation, pythia, external = {}, {}, {}
    with np.load(RESULTS/"frozen/qg_exp.npz") as p, np.load(QG/"herwig_inputs.npz") as h:
        for k, path in zip(METHODS, (RESULTS/f"frozen/{run}.npz", QG/"predictions.npz"), strict=True):
            with np.load(path) as a, np.load(QG/f"herwig_{k}.npz") as b:
                np.testing.assert_array_equal(a["val_targets"], p["val_y"])
                np.testing.assert_array_equal(a["test_targets"], p["test_y"])
                np.testing.assert_array_equal(b["labels"], h["labels"])
                np.testing.assert_array_equal(b["indices"], np.arange(len(h["labels"])))
                np.testing.assert_array_equal(b["keep"], h["keep"])
                validation[k], pythia[k] = a["val_logits"], a["test_logits"]
                external[k] = b["logits"][h["keep"]]
        panels = {
            "pythia": (p["test_y"], p["test_length"], pythia),
            "herwig": (h["labels"][h["keep"]], h["length"][h["keep"]], external),
        }
        with np.load(QG/"generator_slim_draws.npz") as vectors:
            check((p["val_y"], validation), panels, temperature, record, vectors)
    logging.info("Matched the model and generator differences, all resamples, cut counts and intervals")


if __name__ == "__main__":
    main()
