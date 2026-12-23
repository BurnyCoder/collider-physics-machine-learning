"""Fixed-classifier transport between simulations, as specified in reports/reviews/generator-plan.md."""

from math import ceil, hypot

import numpy as np
from scipy.stats import binomtest, norm
from sklearn.metrics import roc_auc_score

from .ablation import paired_loss
from .evidence import binary_scores, bootstrap, independent_metrics, interval

STREAMS = {"pythia": 42, "herwig": 20261224}
MODELS = ("m4a", "slim")
CLASSES = ("gluon", "quark")
# Last three quantities follow reports/reviews/paired-diagnostics-plan.md.
FIELDS = ("accuracy", "roc_auc", "nll", "nll_temp_scaled", "r50", "r30", "brier", "ece_raw", "ece_temp_scaled")


def scores(y, values):
    """Refuse invalid class sets and scores before any sort, cast or comparison."""
    z = binary_scores(values)
    if y.shape != z.shape or set(np.unique(y)) != {0, 1} or not np.isfinite(z).all():
        raise ValueError("Incompatible generator labels and logits")
    return z


def efficiency(accepted):
    """Wilson interval conditional on a numerical threshold selected elsewhere.

    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html
    """
    passed, n = int(accepted.sum()), len(accepted)
    result = binomtest(passed, n)
    limits = result.proportion_ci(confidence_level=.95, method="wilson")
    return {"pass": passed, "n": n, "estimate": passed/n, "ci95": list(map(float, limits))}


def operating_points(val_y, val_z, panels):
    """Transfer the same logit-difference threshold to two different sets of jets."""
    quarks = np.sort(scores(val_y, val_z)[val_y == 1])[::-1]
    result = {}
    for rate in (.5, .3):
        cut = float(quarks[ceil(len(quarks)*rate)-1])
        row = {
            "threshold": cut, "val_quark_pass": int((quarks >= cut).sum()),
            "val_quarks": len(quarks),
        }
        for name in STREAMS:
            y, values = panels[name]
            accept = scores(y, values) >= cut
            row[name] = {label: efficiency(accept[y == i]) for i, label in enumerate(CLASSES)}
        result[str(round(100*rate))] = row
    return result


def population(labels, lengths):
    """Raw multiplicity before the cap and a separate capped, deterministic ranking."""
    if lengths.shape != labels.shape or lengths.dtype.kind not in "iu" or lengths.min() < 1:
        raise ValueError("Expected the raw particle count per jet")
    capped = np.minimum(lengths, 128).astype(np.int64)
    values = {}
    for i, label in enumerate(CLASSES):
        n = lengths[labels == i]
        values[label] = {
            "n": len(n), "mean": float(n.mean()), "median": float(np.median(n)),
            "above_cap": int((n > 128).sum()), "max": int(n.max()),
            "histogram": np.bincount(n.astype(np.int64)).tolist(),
        }
    return {
        "n": len(labels), "multiplicity": values,
        "count_auc": float(roc_auc_score(labels, -capped)),
    }


def within(y, domain, models, temperatures, arrays, repeats):
    """Share resample indices between fixed models within this generator."""
    loss_vectors, statistics, draws = {}, {}, {}
    for model, x in models.items():
        z = scores(y, x)
        t = temperatures[model]
        statistics[model] = independent_metrics(y, z, t)
        loss_vectors[model] = np.logaddexp(0., np.where(y, -z, z))
        if arrays is None:
            draws[model] = bootstrap(y, z, t, repeats, STREAMS[domain], calibration=True)
        else:
            draws[model] = {k: arrays[f"{domain}_{model}_{k}"] for k in FIELDS}
    if len(models) == 2:
        # Form differences on the same jet and draw. The ROC functionals are
        # themselves sample estimates, so their differences are at draw level.
        statistics["paired"] = {k: statistics["m4a"][k]-statistics["slim"][k] for k in FIELDS}
        loss_vectors["paired"] = loss_vectors["m4a"] - loss_vectors["slim"]
        draws["paired"] = {k: draws["m4a"][k]-draws["slim"][k] for k in FIELDS}
    records = {}
    for model, est in statistics.items():
        losses = loss_vectors[model]
        summary = paired_loss(losses, y)
        if abs(summary["estimate"] - est["nll"]) > 1e-12:
            raise ValueError("Unpaired loss calculation")
        records[model] = {
            "values": est, "loss": summary,
            "class_loss": {label: float(losses[y == i].mean()) for i, label in enumerate(CLASSES)},
            "intervals": {k: interval(est[k], draws[model][k]) for k in FIELDS},
        }
    return records, draws


def shift(original, external, first, second):
    """Herwig minus Pythia. Generator-specific samples have no event pairing."""
    delta = {k: external["values"][k]-original["values"][k] for k in FIELDS}
    se = hypot(original["loss"]["se"], external["loss"]["se"])
    margin = float(norm.ppf(.975)) * se
    return {
        "loss": {"estimate": delta["nll"], "se": se, "ci95": [delta["nll"]-margin, delta["nll"]+margin]},
        "intervals": {k: interval(delta[k], second[k]-first[k]) for k in FIELDS},
    }


def evaluate(validation, panels, temperatures, *, repeats=2000, stored=None):
    """Compute each reported estimate. Permit a partial record only for the first model."""
    val_y, val = validation
    names = tuple(k for k in MODELS if k in temperatures)
    if (
        set(panels) != set(STREAMS) or names not in (MODELS[:1], MODELS)
        or set(temperatures) != set(names) or set(val) != set(names)
        or any(set(panel[2]) != set(names) for panel in panels.values()) or repeats < 2
    ):
        raise ValueError("Unexpected models, generator or validation selection")
    expected = {f"{g}_{m}_{k}" for g in STREAMS for m in names for k in FIELDS}
    if stored is not None and (set(stored) != expected or any(
        x.shape != (repeats,) or not np.isfinite(x).all() for x in stored.values()
    )):
        raise ValueError("Invalid generator resamples")

    result = {"repeats": repeats, "seeds": STREAMS, "cuts": {}, "changes": {}}
    draws = {}
    for domain in STREAMS:
        y, lengths, models = panels[domain]
        info, draws[domain] = within(y, domain, models, temperatures, stored, repeats)
        result[domain] = {**population(y, lengths), **info}
    for model in names:
        test = {k: (y, values[model]) for k, (y, _, values) in panels.items()}
        result["cuts"][model] = operating_points(val_y, val[model], test)
    for name in draws["pythia"]:
        result["changes"][name] = shift(
            result["pythia"][name], result["herwig"][name],
            draws["pythia"][name], draws["herwig"][name],
        )
    packed = {f"{domain}_{name}_{k}": draws[domain][name][k]
              for domain in STREAMS for name in names for k in FIELDS}
    return result, packed
