"""Independent verification using two-column log probabilities and explicit indicators.

No imports from the classifier, sampler, audit estimators or renderer.
https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lstsq.html
https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_softmax.html
"""

import json
import logging
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.linalg import lstsq
from scipy.special import log_softmax, softmax
from scipy.stats import sem
from threadpoolctl import threadpool_limits

BASE = Path("results")
CONTROL = BASE / "controls"


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def means(actual, y, match, expected):
    """Replicate the standardization by weighting individual observations."""
    close(actual.mean(), expected["full"])
    close(actual[match].mean(), expected["matched"])
    close(actual[~match].mean(), expected["other"])
    weight = np.zeros(len(y))
    for label, stats in enumerate(expected["classes"]):
        take = (y == label) & ~match
        repeat = (y == label) & match
        weight[take] = np.mean(y == label) / take.sum()
        close([take.sum(), repeat.sum()], [stats["n_other"], stats["n_match"]])
        close([actual[take].mean(), actual[repeat].mean()], [stats["other"], stats["matched"]])
        close((actual[repeat]-actual[take].mean()).sum()/len(y), stats["contribution"])
    close(weight.sum(), 1.)
    close(np.dot(weight, actual), expected["standardized"])
    close(np.dot(1./len(y)-weight, actual), expected["difference"])


def test_rows(d, expected):
    """Read the original train match indicator and independently calculate paired errors."""
    with np.load(BASE / "frozen/top.npz") as x:
        y, match = x["test_y"], x["test_train"]
    losses, accuracy = {}, {}
    for key in ("M2v3", "M2v2", "B1", "B2", "C2"):
        run = d["runs"][key]
        with np.load(BASE / "frozen" / (run["id"]+".npz")) as data:
            logits = data["test_logits"].astype(float)
            np.testing.assert_array_equal(y, data["test_targets"])
        # Reverse columns for argmax to break zero-margin ties in favor of signal.
        accuracy[key] = (1-np.argmax(logits[:, ::-1], axis=1) == y).astype(float)
        losses[key] = -log_softmax(logits, axis=1)[np.arange(len(y)), y]
        for metric, series in [("accuracy", accuracy[key]), ("loss", losses[key])]:
            means(series, y, match, expected["values"][key][metric])
            close(series.mean(), run["full"]["nll" if metric == "loss" else metric])
    for key in ("B1", "B2"):
        item = expected["paired"][key]
        diff = losses["M2v3"] - losses[key]
        means(diff, y, match, item["loss"])
        means(accuracy["M2v3"]-accuracy[key], y, match, item["accuracy"])
        for name, take in [("matched", match), ("other", ~match)]:
            parts = [diff[take & (y == c)] for c in (0, 1)]
            err = np.hypot(*(len(v)*sem(v)/take.sum() for v in parts))
            center = np.average([v.mean() for v in parts], weights=list(map(len, parts)))
            close([center, err], [item[name]["estimate"], item[name]["se"]])
            half = NormalDist().inv_cdf(.975)*err
            close([center-half, center+half], item[name]["ci95"])
    logging.info("Verified duplicate and remaining strata from all %d test rows", len(y))


def ols(q, p):
    """Use one column per jet, omit the first fit indicator, and solve for all states."""
    n, m = q.shape
    jet, fit = np.indices((n, m))
    x = np.column_stack((q.ravel(), np.eye(n)[jet.ravel()], np.eye(m)[fit.ravel(), 1:]))
    b, _, rank, _ = lstsq(x, 100*p.reshape(n*m, -1), lapack_driver="gelsy")
    if rank != x.shape[1]:
        raise ValueError("This empirical design has no unique coefficient")
    return b[0]


def matched_inputs(v):
    """Read train and A rows by first occurrence, before consulting any fit."""
    with np.load(CONTROL / "inputs.npz") as raw:
        y = raw["train"]
        b = raw["assessment"]
    with np.load(BASE / "frozen/top_source_groups.npz") as archive:
        dist = archive["full"]
    n = len(y)
    repeated = {i-int(dist[i]) for i in np.flatnonzero(dist[:n])}
    joined = {}
    shared = multiple = 0
    for j in range(v["size"]):
        source = n+j-int(dist[n+j])
        if source < n:
            shared += 1
            if source in repeated:
                multiple += 1
            else:
                joined.setdefault(source, j)
    observed = {"shared": shared, "ambiguous": multiple, "repeated": shared-multiple-len(joined),
                "kept": len(joined), "b_matches": sum(n+i-int(dist[n+i]) < n for i in b)}
    if observed != v["matching"]:
        raise ValueError("Training match counts changed")
    return np.array(list(joined)), np.array(list(joined.values())), y


def validation(v):
    """Compare coefficients including every leave-one-fit-out sensitivity."""
    training, val, y = matched_inputs(v)
    with np.load(CONTROL / f"order-{v['seed']}.npz") as x:
        order = x["order"]
    positions = {row: i for i, row in enumerate(order)}
    halves = [positions.get(i, len(order)) // (len(order)//2) for i in training]
    p, q = [], []
    for seed in v["seeds"]:
        # Rebuild targets by permuting the vector itself.
        q.append(np.random.default_rng(seed).permutation(y)[training])
        filename = f"validation_c1a_s{v['seed']}_p{seed}-selection.npz"
        with np.load(CONTROL / filename) as x:
            logits = x["logits"][:, val, :].astype(float)
        p.append(softmax(logits, axis=2)[:, :, 1].T)
    probs, target = np.stack(p, axis=1), np.stack(q, axis=1)
    count = 0
    for name, groups in {"first": [0], "second": [1], "used": [0, 1], "unused": [2]}.items():
        result = v["groups"][name]
        select = np.isin(halves, groups)
        close(int(select.sum()), result["n"])
        for omit in [None, *range(len(p))]:
            include = [i for i in range(len(p)) if i != omit]
            estimates = ols(target[select][:, include], probs[select][:, include])
            expected = [s["estimate"] if omit is None else s["omit"][omit] for s in result["states"]]
            close(estimates, expected)
            count += len(expected)
    logging.info("Verified %d coefficients with explicit input and fit indicators", count)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    archive = json.loads((BASE / "_overlap_loss.json").read_bytes())
    with threadpool_limits(limits=1):
        test_rows(json.loads(Path("site/data.json").read_bytes()), archive["test"])
        validation(archive["validation"])
