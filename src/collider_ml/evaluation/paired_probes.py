"""Differences in held-out R² for fixed probes. See reports/reviews/paired-diagnostics-plan.md."""

import numpy as np
from threadpoolctl import threadpool_limits

from collider_ml.publication.data import RESULTS, read

from .control_records import check_numbers, load_arrays
from .direct import BASELINES, CANDIDATES
from .evidence import interval
from .probe_check import REPEATS, RESAMPLE, SEED, TARGETS, predictions, score_draws, scoring

FOLDER = RESULTS / "probes"
FILE = FOLDER / "paired.json"
TOP = [(a, b) for a in CANDIDATES for b in (*BASELINES, "M2v2") if a != b]
QG = [("M4a", "slim")]
PREFIX = "readout-"


def compare(targets, outputs, scores, pairs):
    """Match the original marginal intervals before subtracting R² in shared draws.

    With the same ground truth and sample, both R² scores have the same denominator.
    https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
    """
    estimates = {f"{a}-{b}": {} for a, b in pairs}
    names = list(dict.fromkeys(k for pair in pairs for k in pair))
    sizes = {}
    for key, y in targets.items():
        sizes.setdefault(len(y), []).append(key)
    for n, keys in sizes.items():
        # One matrix multiplication per batch covers all targets with the same retained length.
        columns = [(key, k) for key in keys for k in names]
        truth, pred = [], []
        for key, k in columns:
            x = targets[key]
            p = outputs[k][key+"-fixed"]
            if x.shape != (n,) or p.shape != (n,) or scores[k][key]["n_test"] != n:
                raise ValueError(f"{key} must have matched rows for every model")
            truth.append(x)
            pred.append(p)
        with threadpool_limits(limits=1):
            values = score_draws(np.column_stack(truth), np.column_stack(pred))
        draws = dict(zip(columns, values.T, strict=True))
        for key in keys:
            y = targets[key]
            total = np.sum((y-y.mean())**2)
            observed = {}
            for k in names:
                item = scores[k][key]["fixed"]
                observed[k] = item["estimate"]
                errors = y-outputs[k][key+"-fixed"]
                np.testing.assert_allclose(1.-np.sum(errors**2)/total, observed[k], atol=1e-12, rtol=0)
                bounds = np.quantile(draws[key, k], [.025, .975])
                np.testing.assert_allclose(bounds, item["ci95"], atol=1e-12, rtol=0)
            for a, b in pairs:
                diff = observed[a]-observed[b]
                estimates[f"{a}-{b}"][key] = {
                    "n": n, "left": observed[a], "right": observed[b],
                    **interval(diff, draws[key, a]-draws[key, b]),
                }
    return estimates


def targets(task):
    """Use one verified mask and one numerical observable per task, split and row."""
    info = read("probes/observables")
    observations = load_arrays(FOLDER/"observables.npz", info["arrays_sha256"])
    mask = read("_split_audit")[task]["panel_sha256"]
    masks = load_arrays(RESULTS / f"frozen/{task}.npz", mask)
    return observations, masks, {"observables_sha256": info["arrays_sha256"], "masks_sha256": mask}


def slim_predictions(features, original):
    """Fit only the auxiliary validation regressions, checking the historical readout first."""
    obs, masks, _ = targets("qg_exp")
    with threadpool_limits(limits=1):
        estimates, _ = predictions(features, "qg_exp", obs, masks, original)
    return {PREFIX+k: v for k, v in estimates.items()}


def report(task="top", slim=None):
    """Regenerate only from the public targets, masks and held-out predictions."""
    if task not in ("top", "qg_exp") or (task == "qg_exp") != (slim is not None):
        raise ValueError("Wrong task or missing matching Pythia readout")
    obs, masks, hashes = targets(task)
    y = {}
    for k in TARGETS:
        values = obs[task+"-test-"+k]
        y[k] = values[masks["test_keep"][:len(values)]]
    outputs, scores = {}, {}
    pairs = TOP if task == "top" else QG
    for name in dict.fromkeys(k for pair in pairs for k in pair):
        if name == "slim":
            outputs[name] = {k[len(PREFIX):]: v for k, v in slim.items() if k.startswith(PREFIX)}
            with threadpool_limits(limits=1):
                scores[name] = scoring(task, obs, masks, outputs[name])
            continue
        item = read("probes/"+name)
        if (
            item["task"] != task or (item["seed"], item["repeats"]) != (RESAMPLE, REPEATS)
            or any(item[k] != hashes[k] for k in ("observables_sha256", "masks_sha256"))
        ):
            raise ValueError("Original probe uses a different panel or protocol")
        hashes[name] = item["predictions_sha256"]
        outputs[name] = load_arrays(FOLDER / f"{name}-predictions.npz", hashes[name])
        scores[name] = item["scores"]
    data = {"inputs": hashes, "pairs": compare(y, outputs, scores, pairs), "seed": RESAMPLE, "draws": REPEATS}
    if slim is not None:
        data.update(slim=scores["slim"], permutation_seed=SEED)
    return data


def verified():
    """Catch missing or extra comparisons as well as altered estimates."""
    actual, saved = report(), read("probes/paired")
    if actual["inputs"] != saved["inputs"] or actual["pairs"].keys() != saved["pairs"].keys():
        raise ValueError("Inputs or paired readout comparisons have changed")
    for record in saved["pairs"].values():
        if set(record) != set(TARGETS):
            raise ValueError("Incomplete target set")
    check_numbers(actual["pairs"], saved["pairs"])
    if (saved["seed"], saved["draws"]) != (RESAMPLE, REPEATS):
        raise ValueError("Readout resampling rule changed")
    return saved
