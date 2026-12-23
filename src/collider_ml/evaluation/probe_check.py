"""Independent fixed-penalty readouts and FastJet reference for probe-check-plan.md."""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# Publicly fixed source order and readout targets. The two C1 controls have no probes.
MODELS = ("M2v3", "B2", "B1", "M2v2", "C2", "M4a")
TAUS = ("tau1", "tau2", "tau3", "tau21", "tau32")
BASIC = ("jet_mass", "jet_pt", "jet_eta", "multiplicity")
TARGETS = BASIC + TAUS + tuple("kt_" + k for k in TAUS)
PREFIX = 10000
SUBSTRUCTURE = 2000
SEED = 20261222
RESAMPLE = 42
REPEATS = 2000


def fastjet_observables(table, n):
    """Match the reference program's ordered rows and the historical ratio denominator."""
    if (
        table.shape != (n, 4)
        or not np.isfinite(table).all()
        or not np.array_equal(table[:, 0], np.arange(n))
        or (table[:, 1:] < 0).any()
    ):
        raise ValueError("Invalid FastJet row IDs or measurements")
    a, b, c = table[:, 1:].T
    return {
        "kt_tau1": a, "kt_tau2": b, "kt_tau3": c,
        "kt_tau21": b / np.maximum(a, 1e-6), "kt_tau32": c / np.maximum(b, 1e-6),
    }


def ridge(x, z, y):
    """Confirm sklearn's unpenalized intercept and unit penalty with centered normal equations."""
    # https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html
    if len(x) != len(y) or len(y) < 2:
        raise ValueError("Missing or mismatched validation targets")
    pred = Ridge(alpha=1.0, solver="svd").fit(x, y).predict(z)
    center = x.mean(axis=0)
    design = x - center
    mean = y.mean()
    w = np.linalg.solve(design.T @ design + np.eye(design.shape[1]), design.T @ (y - mean))
    np.testing.assert_allclose(pred, (z - center) @ w + mean, rtol=1e-8, atol=1e-8)
    return pred


def original_scale(x, z, y, n):
    """Change only the penalty on the historical rows. The scaler uses the longer validation prefix."""
    s = StandardScaler().fit(x)
    return ridge(s.transform(x[:len(y)]), s.transform(z[:n]), y)


def fixed_fits(x, z, y, train_keep, test_keep):
    """Use only the retained validation rows, including when fitting the scaler for short targets."""
    if (
        len(x) != len(train_keep) or len(x) < len(y) or len(z) < len(test_keep)
        or train_keep.dtype != bool or test_keep.dtype != bool
    ):
        raise ValueError("Invalid validation or test prefix")
    use = train_keep[:len(y)]
    val = x[:len(y)][use]
    target = y[use]
    scaler = StandardScaler().fit(val)
    a, b = scaler.transform(val), scaler.transform(z[:len(test_keep)][test_keep])
    return {
        "fixed": ridge(a, b, target),
        "permuted": ridge(a, b, np.random.default_rng(SEED).permutation(target)),
        "constant": np.full(len(b), target.mean()),
    }


def score_draws(y, pred, repeats=REPEATS):
    """Resample rows jointly across columns and recompute each R² denominator on each draw."""
    # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html
    if (
        pred.shape != y.shape or y.ndim != 2 or not len(y) or repeats < 1
        or not np.isfinite(y).all() or not np.isfinite(pred).all()
    ):
        raise ValueError("Expected matched finite target and prediction columns")
    rng = np.random.default_rng(RESAMPLE)
    n = len(y)
    # Center before accumulating moments to reduce cancellation. Each column has
    # a different target or readout, but the resampled multiplicities are shared.
    centered = y - y.mean(axis=0)
    moments = np.column_stack((centered, centered**2, (pred - y)**2))
    draws = np.empty((repeats, y.shape[1]))
    for start in range(0, repeats, 64):
        group = draws[start:start+64]
        ids = rng.integers(n, size=(len(group), n))
        counts = np.stack([np.bincount(row, minlength=n) for row in ids])
        total, squares, errors = np.hsplit(counts @ moments, 3)
        denominator = squares - total**2 / n
        if np.any(denominator <= 0):
            raise ValueError("R² is undefined for a constant resampled target")
        group[:] = 1 - errors / denominator
    return draws


def score_intervals(y, pred, repeats=REPEATS):
    """Keep the original marginal intervals and allow differences before taking quantiles."""
    return np.quantile(score_draws(y, pred, repeats), (0.025, 0.975), axis=0).T


def design_matrices(features):
    """Promote exported float32 design matrices before all computations, including standardization."""
    x, z = (np.asarray(features[k], dtype=np.float64) for k in ("val", "test"))
    if (
        x.ndim != 2 or x.shape != z.shape or len(x) != PREFIX or x.shape[1] == 0
        or not np.isfinite(x).all() or not np.isfinite(z).all()
    ):
        raise ValueError("Malformed frozen design matrices")
    return x, z


def predictions(features, task, obs, masks, verified):
    """Fit on validation rows only. A scaler and coefficients cannot see any test targets."""
    from .diagnostics import run_linear_probes

    x, z = design_matrices(features)
    val, test = [
        {k: obs[f"{task}-{split}-{k}"] for k in TARGETS} for split in ("val", "test")
    ]
    # Reproduce all historical unfiltered R² values before the changed readout.
    old = BASIC + TAUS
    check = run_linear_probes(x, {k: val[k] for k in old}, z, {k: test[k] for k in old})
    for k in old:
        item, expected = check[k], verified[k]
        if (
            abs(item["r2"] - expected["r2"]) > 1e-8
            or item["best_alpha"] != expected["best_alpha"]
        ):
            raise ValueError(f"{k} original probe no longer matches")
    result = {}
    keep = masks["val_keep"][:PREFIX]
    for k in TARGETS:
        n = PREFIX if k in BASIC else SUBSTRUCTURE
        if val[k].shape != (n,) or test[k].shape != (n,):
            raise ValueError(f"Inconsistent source length for {k}")
        if k in old:
            result[f"{k}-full"] = original_scale(x, z, val[k], n)
        for key, value in fixed_fits(x, z, val[k], keep, masks["test_keep"][:n]).items():
            result[f"{k}-{key}"] = value
    return result, check


def scoring(task, obs, masks, values, resample=True):
    """Recalculate all estimates from the test predictions. Intervals use common indices by length."""
    from sklearn.metrics import r2_score

    by_size, result = {}, {}
    for k in TARGETS:
        y = obs[f"{task}-test-{k}"]
        n = len(y)
        retained = masks["test_keep"][:n]
        truth = y[retained]
        row = {
            "n_val": int(masks["val_keep"][:n].sum()),
            "n_test": len(truth),
        }
        if k in BASIC + TAUS:
            row["full"] = float(r2_score(y, values[f"{k}-full"], force_finite=False))
        for mode in ("fixed", "permuted", "constant"):
            prediction = values[f"{k}-{mode}"]
            row[mode] = {"estimate": float(r2_score(truth, prediction, force_finite=False))}
            by_size.setdefault(n, []).append((truth, prediction, row[mode]))
        result[k] = row
    if resample:
        for cols in by_size.values():
            y, pred, cells = zip(*cols, strict=True)
            bounds = score_intervals(np.column_stack(y), np.column_stack(pred))
            for cell, interval in zip(cells, bounds, strict=True):
                cell["ci95"] = interval.tolist()
    return result
