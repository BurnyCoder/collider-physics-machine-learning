"""Standard collider physics jet-tagging metrics, calibration, and statistical inference.

Global context:
    Local estimators inspired by ParT (https://arxiv.org/abs/2202.03772) and
    OmniLearned (https://arxiv.org/abs/2510.24066). See reports/preregistration.md §3.
      - Binary (Top, QG_exp): Accuracy, ROC AUC, R_50, R_30, NLL, Brier, raw ECE, and
        val-calibrated temperature-scaled ECE (fitted strictly on `val`, never `test`).
      - Multi-class (JetClass 10-class): Accuracy, macro OvO ROC AUC, and all 9 per-class
        background rejections vs. QCD (50%, except 99% for Hqql and 99.5% for Tbl).
      - Class-stratified 95% bootstrap intervals, with the draw count chosen per analysis.
      - Two-sided Welch / paired t-tests and Holm-Bonferroni family-wise error control.

References:
    - https://arxiv.org/abs/1902.09914 and https://zenodo.org/records/2603256
    - https://arxiv.org/abs/2202.03772 Eq. (2), footnote 3 and Table 1
    - Guo et al. (2017), Temperature Scaling & ECE, arXiv:1706.04599
    - Holm (1979), A Simple Sequentially Rejective Multiple Test Procedure, Scand. J. Stat.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from scipy.special import log_softmax
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.utils.validation import column_or_1d

# https://github.com/jet-universe/particle_transformer/blob/2925bdb249e8ef78560cc2b9b651eda3615da8c7/dataloader.py
JETCLASS_CLASSES: tuple[str, ...] = (
    "QCD",
    "Hbb",
    "Hcc",
    "Hgg",
    "H4q",
    "Hqql",
    "Zqq",
    "Wqq",
    "Tbqq",
    "Tbl",
)

# Signal efficiency targets per JetClass signal channel (ParT Table 1 convention)
JETCLASS_EFF_TARGETS: dict[str, float] = {
    "Hbb": 0.50,
    "Hcc": 0.50,
    "Hgg": 0.50,
    "H4q": 0.50,
    "Hqql": 0.99,
    "Zqq": 0.50,
    "Wqq": 0.50,
    "Tbqq": 0.50,
    "Tbl": 0.995,
}


def _observed(values):
    """Reject missing entries and imaginary components before conversion discards them.

    https://numpy.org/doc/stable/reference/generated/numpy.ma.is_masked.html
    https://numpy.org/doc/stable/reference/generated/numpy.exceptions.ComplexWarning.html
    """
    if np.ma.is_masked(values) or np.iscomplexobj(values):
        raise ValueError("Metrics require unmasked real observations")
    return values


def logits_to_probs_np(logits: np.ndarray) -> np.ndarray:
    """Convert raw 1-logit or C-logit NumPy array into probabilities `(N, C)` or `(N,)`."""
    arr = np.asarray(_observed(logits), dtype=np.float64)
    if arr.ndim == 1 or arr.shape[-1] == 1:
        z = arr.reshape(-1)
        # Numerically stable sigmoid avoiding overflow on extreme logits
        pos = z >= 0
        out = np.empty_like(z)
        out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        ez = np.exp(z[~pos])
        out[~pos] = ez / (1.0 + ez)
        return out
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _aligned_scores(y_true, scores):
    """Check hard class indices before any integer conversion or NumPy broadcasting.

    Integer targets follow https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
    A single column expresses the positive class score in a binary problem.
    """
    # Accept a column of hard labels. Flattening multiple columns invents observations.
    # https://scikit-learn.org/stable/modules/generated/sklearn.utils.validation.column_or_1d.html
    raw = column_or_1d(_observed(y_true))
    arr = np.asarray(_observed(scores), dtype=np.float64)
    if arr.ndim not in (1, 2) or not len(raw) or len(arr) != len(raw) or not arr.size:
        raise ValueError("Expected a nonempty score vector or matrix aligned to the labels")
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    k = 2 if arr.ndim == 1 else arr.shape[1]
    if not np.isfinite(arr).all() or not np.isin(raw, np.arange(k)).all():
        raise ValueError("Expected finite scores and integer labels in the class range")
    return raw.astype(np.int64), arr


def background_rejection_at_tpr(y_true: np.ndarray, y_score: np.ndarray, target_tpr: float) -> float:
    """Interpolate rejection on the empirical ROC with a historical half-event FPR floor.

    Local explanation:
        Uses `searchsorted(tpr, target_tpr, side="left")` so exact `tpr == target_tpr` plateaus
        use the first matching point. Interpolation within ties and the half-event floor
        differ from OmniLearned's attainable-cut convention. At zero observed background
        the returned cap is a numerical convention, not a measured finite rejection.
        https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html
    """
    if not 0 < target_tpr <= 1:
        raise ValueError("Signal efficiency must lie in (0, 1]")
    y, s = _aligned_scores(y_true, y_score)
    if s.ndim != 1:
        raise ValueError("Rejection requires a single ranking score per jet")
    n_neg = int(np.sum(y == 0))
    if n_neg == 0 or int(np.sum(y == 1)) == 0:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    idx = int(np.searchsorted(tpr, target_tpr, side="left"))
    if idx <= 0:
        fpr_at_eff = float(fpr[0])
    elif idx >= len(tpr):
        fpr_at_eff = float(fpr[-1])
    elif abs(float(tpr[idx]) - target_tpr) <= 1e-12:
        fpr_at_eff = float(fpr[idx])
    else:
        t0, t1 = float(tpr[idx - 1]), float(tpr[idx])
        f0, f1 = float(fpr[idx - 1]), float(fpr[idx])
        w = (target_tpr - t0) / max(t1 - t0, 1e-15)
        fpr_at_eff = f0 + w * (f1 - f0)
    min_fpr = 0.5 / n_neg
    return float(1.0 / max(fpr_at_eff, min_fpr))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) over `n_bins` equal-width confidence bins.

    Ref: https://proceedings.mlr.press/v70/guo17a.html Eq. (3). Local bins include
    the lower boundary and exclude the upper, except that the last includes one.
    All binary input layouts choose class one on a tie.
    """
    y, p = _aligned_scores(y_true, probs)
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or n_bins <= 0:
        raise ValueError("The number of calibration bins must be a positive integer")
    if np.any((p < 0) | (p > 1)) or (
        p.ndim == 2 and not np.allclose(p.sum(axis=1), 1.0, atol=1e-6, rtol=0)
    ):
        raise ValueError("Expected probabilities in [0,1] with normalized multiclass rows")
    if p.ndim == 1:
        conf = np.where(p >= 0.5, p, 1.0 - p)
        pred = (p >= 0.5).astype(np.int64)
    else:
        pred = (p[:, 1] >= p[:, 0]) if p.shape[1] == 2 else np.argmax(p, axis=-1)
        conf = np.max(p, axis=-1)
    return _confidence_ece(y, pred, conf, int(n_bins))


def _confidence_ece(y, pred, conf, n_bins=15):
    """Bin the same decisions used for accuracy, even if softmax rounded them to ties."""
    if not np.isfinite(conf).all():
        raise ValueError("Nonfinite confidence after converting logits")
    acc = (pred == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = float(len(y))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (conf >= lo) & (conf <= hi) if i == n_bins - 1 else (conf >= lo) & (conf < hi)
        count = int(np.sum(in_bin))
        if count > 0:
            ece += (count / n_total) * abs(float(np.mean(acc[in_bin])) - float(np.mean(conf[in_bin])))
    return float(ece)


def fit_temperature_scaling(val_logits: np.ndarray, val_targets: np.ndarray) -> float:
    """Fit a single positive scalar temperature `T` strictly on validation logits minimizing NLL.

    Temperature calibration (https://arxiv.org/abs/1706.04599):
        Fit `T` on `val` and apply `test_logits / T`
        when evaluating post-hoc calibration. Separate input overlap must be audited.
    """
    targets, logits = _aligned_scores(val_targets, val_logits)
    logits_t = torch.tensor(logits, dtype=torch.float64)
    y_t = torch.tensor(targets, dtype=torch.long)
    log_temp = torch.zeros(1, dtype=torch.float64, requires_grad=True)

    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=100, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=1e-3, max=1e3)
        scaled = logits_t / temp
        if scaled.ndim == 1 or scaled.shape[-1] == 1:
            loss = F.binary_cross_entropy_with_logits(scaled.view(-1), y_t.to(torch.float64))
        else:
            loss = F.cross_entropy(scaled, y_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temp).clamp(min=1e-3, max=1e3).item())


def logits_to_log_odds_np(logits: np.ndarray) -> np.ndarray:
    """Convert 1-logit or 2-logit binary array into FP64 log-odds `z = l_1 - l_0` (avoids sigmoid saturation)."""
    arr = np.asarray(_observed(logits), dtype=np.float64)
    if arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1):
        return arr.reshape(-1)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("Expected one score or two logits per binary prediction")
    return arr[:, 1] - arr[:, 0]


def _validate_binary(y: np.ndarray, scores: np.ndarray) -> None:
    """Reject partial panels and invalid classes before ranking or resampling."""
    if y.shape != scores.shape or not np.isfinite(scores).all() or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected one finite score per label and both binary classes")


def compute_binary_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    temperature: float | None = None,
) -> dict[str, float]:
    """Compute complete binary jet-tagging metric suite (Top Tagging & QG_exp).

    Returns accuracy, ROC AUC, R_50, R_30, NLL, Brier score, raw ECE, and (if `temperature`
    fitted on `val` is provided) temperature-scaled NLL and ECE.
    """
    y = column_or_1d(_observed(y_true))
    arr = np.asarray(_observed(logits), dtype=np.float64)
    # Rank on FP64 log odds because large distinct logits can have identical floating-point probabilities.
    log_odds = logits_to_log_odds_np(arr)
    _validate_binary(y, log_odds)
    probs = logits_to_probs_np(arr)
    p_sig = probs if probs.ndim == 1 else probs[:, 1]
    signed = np.where(y == 1, -log_odds, log_odds)

    pred = log_odds >= 0.0
    acc = float(np.mean(pred == y))
    auc = float(roc_auc_score(y, log_odds))
    r50 = background_rejection_at_tpr(y, log_odds, 0.50)
    r30 = background_rejection_at_tpr(y, log_odds, 0.30)
    nll = float(np.logaddexp(0.0, signed).mean())
    brier = float(np.mean((p_sig - y) ** 2))
    ece_raw = _confidence_ece(y, pred, np.where(pred, p_sig, 1.0-p_sig))

    out: dict[str, float] = {
        "accuracy": acc,
        "roc_auc": auc,
        "r50": r50,
        "r30": r30,
        "nll": nll,
        "brier": brier,
        "ece_raw": ece_raw,
    }
    if temperature is not None:
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be finite and positive")
        # A positive temperature preserves the decision. Remove any common offset
        # before scaling so separately rounded columns cannot alter the margin.
        confidence = logits_to_probs_np(np.abs(log_odds) / float(temperature))
        out["val_temperature"] = float(temperature)
        out["nll_temp_scaled"] = float(np.logaddexp(0.0, signed / temperature).mean())
        out["ece_temp_scaled"] = _confidence_ece(y, pred, confidence)
    return out


def compute_multiclass_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    class_names: tuple[str, ...] = JETCLASS_CLASSES,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Compute JetClass 10-class metrics (Accuracy, macro OvO AUC, 9 per-class rejections vs QCD).

    See https://arxiv.org/abs/2202.03772 Table 1. Mean log rejection is a local summary.
    """
    y, arr = _aligned_scores(y_true, logits)
    if tuple(class_names) != JETCLASS_CLASSES or arr.shape != (len(y), len(class_names)):
        raise ValueError("JetClass requires aligned labels and finite logits in the declared class order")
    if temperature is not None and (not np.isfinite(temperature) or temperature <= 0):
        raise ValueError("Temperature must be finite and positive")
    probs = logits_to_probs_np(arr)
    preds = np.argmax(arr, axis=-1)

    acc = float(np.mean(preds == y))
    # Macro One-vs-One ROC AUC (official JetClass convention)
    present_classes = np.unique(y)
    if len(present_classes) == probs.shape[1]:
        macro_ovo_auc = float(roc_auc_score(y, probs, multi_class="ovo", average="macro"))
    else:
        macro_ovo_auc = float("nan")

    # Avoid cancellation from subtracting a large logit after computing logsumexp.
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_softmax.html
    rows = (np.arange(len(y)), y)
    nll = float(-log_softmax(arr, axis=1)[rows].mean())
    ece_raw = _confidence_ece(y, preds, probs[rows[0], preds])

    # Rank by the logit of p_c / (p_c + p_0) for each signal versus QCD (class zero).
    rejections: dict[str, float] = {}
    qcd_mask = y == 0
    for idx, cname in enumerate(class_names):
        if idx == 0:
            continue
        sig_mask = y == idx
        both = qcd_mask | sig_mask
        if not np.any(sig_mask) or not np.any(qcd_mask):
            rejections[f"r_{cname}"] = float("nan")
            continue
        y_bin = (y[both] == idx).astype(np.int64)
        score = arr[both, idx] - arr[both, 0]  # log-odds of the conditional probability
        eff = JETCLASS_EFF_TARGETS.get(cname, 0.50)
        rejections[f"r_{cname}"] = background_rejection_at_tpr(y_bin, score, eff)

    valid_rejs = [v for v in rejections.values() if np.isfinite(v)]
    out: dict[str, Any] = {
        "accuracy": acc,
        "macro_ovo_auc": macro_ovo_auc,
        "nll": nll,
        "ece_raw": ece_raw,
        "mean_log_rejection": float(np.mean(np.log(valid_rejs))) if len(valid_rejs) == len(rejections) else float("nan"),
        "per_class_rejections": rejections,
    }
    if temperature is not None:
        # Shift before division. See https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.softmax.html
        scaled = (arr - arr.max(axis=1, keepdims=True)) / float(temperature)
        cal_probs = logits_to_probs_np(scaled)
        out["val_temperature"] = float(temperature)
        out["nll_temp_scaled"] = float(-log_softmax(scaled, axis=1)[rows].mean())
        out["ece_temp_scaled"] = _confidence_ece(y, preds, cal_probs[rows[0], preds])
    return out


def stratified_bootstrap_binary(
    y_true: np.ndarray,
    logits_a: np.ndarray,
    logits_b: np.ndarray | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute stratified bootstrap 95% CIs (and paired differences if `logits_b` is given).

    Sampling unit:
        Resamples signal and background jets separately to preserve exact class balance. When
        `logits_b` is supplied, both models share the exact same bootstrap jet indices so
        differences account for covariance on shared test jets. This conditions on the fitted
        models. p_gt_zero is a fraction of positive draws, not a p-value.
    """
    rng = np.random.default_rng(seed)
    y = column_or_1d(_observed(y_true))
    sa = logits_to_log_odds_np(logits_a)
    sb: np.ndarray | None = logits_to_log_odds_np(logits_b) if logits_b is not None else None
    _validate_binary(y, sa)
    if sb is not None:
        _validate_binary(y, sb)
    if n_bootstrap < 2:
        raise ValueError("At least two bootstrap replicates are required")

    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    # Pre-allocate metric sample arrays
    samples_a = {k: np.empty(n_bootstrap, dtype=np.float64) for k in ("r30", "r50", "roc_auc", "accuracy")}
    diffs = {k: np.empty(n_bootstrap, dtype=np.float64) for k in ("r30", "r50", "roc_auc", "accuracy")} if sb is not None else None

    def _interp_rej(tpr_arr: np.ndarray, fpr_arr: np.ndarray, target: float, min_fpr: float) -> float:
        idx = int(np.searchsorted(tpr_arr, target, side="left"))
        if idx <= 0:
            f_val = float(fpr_arr[0])
        elif idx >= len(tpr_arr):
            f_val = float(fpr_arr[-1])
        elif abs(float(tpr_arr[idx]) - target) <= 1e-12:
            f_val = float(fpr_arr[idx])
        else:
            t0, t1 = float(tpr_arr[idx - 1]), float(tpr_arr[idx])
            f0, f1 = float(fpr_arr[idx - 1]), float(fpr_arr[idx])
            w = (target - t0) / max(t1 - t0, 1e-15)
            f_val = f0 + w * (f1 - f0)
        return float(1.0 / max(f_val, min_fpr))

    def _prepare_score_ranks(z_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        """Pre-sort scores ONCE into unique descending tie-buckets for O(N) bincount ROC evaluation."""
        order = np.argsort(-z_arr, kind="mergesort")
        z_ord = z_arr[order]
        is_new = np.empty(len(z_ord), dtype=np.int64)
        is_new[0] = 0
        is_new[1:] = (z_ord[1:] != z_ord[:-1]).astype(np.int64)
        ranks_ord = np.cumsum(is_new)
        n_buckets = int(ranks_ord[-1]) + 1
        ranks = np.empty(len(z_arr), dtype=np.int64)
        ranks[order] = ranks_ord
        correct = ((z_arr >= 0.0).astype(np.int64) == y).astype(np.int64)
        return ranks[pos_idx], ranks[neg_idx], correct[pos_idx], correct[neg_idx], n_buckets

    def _roc_from_ranks(
        pos_ranks: np.ndarray,
        neg_ranks: np.ndarray,
        pos_corr: np.ndarray,
        neg_corr: np.ndarray,
        n_buckets: int,
        p_local: np.ndarray,
        n_local: np.ndarray,
    ) -> tuple[float, float, float, float]:
        """Exact tie-preserving R30, R50, ROC AUC, and accuracy via O(N) bincount."""
        p_cnt = np.bincount(pos_ranks[p_local], minlength=n_buckets)
        n_cnt = np.bincount(neg_ranks[n_local], minlength=n_buckets)
        nz = (p_cnt + n_cnt) > 0
        tp = np.r_[0, np.cumsum(p_cnt[nz])]
        fp = np.r_[0, np.cumsum(n_cnt[nz])]
        tpr = tp / float(n_pos)
        fpr = fp / float(n_neg)
        auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
        min_fpr = 0.5 / n_neg
        r30 = _interp_rej(tpr, fpr, 0.30, min_fpr)
        r50 = _interp_rej(tpr, fpr, 0.50, min_fpr)
        acc = float((int(pos_corr[p_local].sum()) + int(neg_corr[n_local].sum())) / float(n_pos + n_neg))
        return r30, r50, auc, acc

    pos_r_a, neg_r_a, pos_c_a, neg_c_a, nb_a = _prepare_score_ranks(sa)
    prep_b = _prepare_score_ranks(sb) if sb is not None else None
    for b in range(n_bootstrap):
        p_local = rng.integers(0, n_pos, size=n_pos)
        n_local = rng.integers(0, n_neg, size=n_neg)
        r30_a, r50_a, auc_a, acc_a = _roc_from_ranks(pos_r_a, neg_r_a, pos_c_a, neg_c_a, nb_a, p_local, n_local)
        samples_a["r30"][b] = r30_a
        samples_a["r50"][b] = r50_a
        samples_a["roc_auc"][b] = auc_a
        samples_a["accuracy"][b] = acc_a

        if prep_b is not None and diffs is not None:
            r30_b, r50_b, auc_b, acc_b = _roc_from_ranks(*prep_b, p_local, n_local)
            diffs["r30"][b] = r30_a - r30_b
            diffs["r50"][b] = r50_a - r50_b
            diffs["roc_auc"][b] = auc_a - auc_b
            diffs["accuracy"][b] = acc_a - acc_b

    def _summarize(arr: np.ndarray) -> dict[str, float]:
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)),
            "ci95_low": float(np.percentile(arr, 2.5)),
            "ci95_high": float(np.percentile(arr, 97.5)),
        }

    result: dict[str, Any] = {
        "n_bootstrap": n_bootstrap,
        "model_a": {k: _summarize(v) for k, v in samples_a.items()},
    }
    if diffs is not None:
        result["paired_diff_a_minus_b"] = {
            k: {**_summarize(v), "p_gt_zero": float(np.mean(v > 0.0))} for k, v in diffs.items()
        }
    return result


def multi_seed_comparison(
    values_a: list[float],
    values_b: list[float],
    paired: bool = True,
    bootstrap_std_a: float = 0.0,
    bootstrap_std_b: float = 0.0,
) -> dict[str, float | str]:
    """Run a two-sided paired or Welch t-test on independent training replicates.

    Statistical scope:
        Paired inputs must already be aligned by seed. The quadrature summaries
        are descriptive and do not estimate the SE of a paired difference.
    """
    a = np.asarray(_observed(values_a), dtype=np.float64)
    b = np.asarray(_observed(values_b), dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Expected finite one-dimensional seed panels")
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Need at least 2 seeds per arm for multi-seed significance testing.")
    if paired and len(a) != len(b):
        raise ValueError("Paired seeds require equal panel sizes")
    if any(not np.isfinite(sd) or sd < 0 for sd in (bootstrap_std_a, bootstrap_std_b)):
        raise ValueError("Each bootstrap standard deviation must be finite and nonnegative")

    # Use the same near-constant safeguard as R's t.test. For paired designs
    # both the effect and the threshold use the sample of within-pair differences.
    # https://github.com/wch/r-source/blob/trunk/src/library/stats/R/t.test.R
    std_a = float(np.std(a, ddof=1))
    std_b = float(np.std(b, ddof=1))
    if paired:
        delta = a - b
        contrast = np.mean(delta)
        scale = abs(contrast)
        se = np.std(delta, ddof=1) / np.sqrt(len(delta))
    else:
        contrast = np.mean(a) - np.mean(b)
        scale = max(abs(np.mean(a)), abs(np.mean(b)))
        se = np.hypot(std_a / np.sqrt(len(a)), std_b / np.sqrt(len(b)))
    if not np.isfinite(se) or se == 0 or se < 10 * np.finfo(float).eps * scale:
        raise ValueError("No reliable empirical variance for the requested t-test")
    if paired:
        res = stats.ttest_rel(a, b, alternative="two-sided")
        test_name = "paired_t"
    else:
        res = stats.ttest_ind(a, b, equal_var=False, alternative="two-sided")
        test_name = "welch_t"

    ci = res.confidence_interval(confidence_level=0.95)
    if not np.isfinite([res.statistic, res.pvalue, ci.low, ci.high, contrast]).all():
        raise ValueError("Nonfinite t-test result")
    return {
        "test": test_name,
        "ci95_low": float(ci.low),
        "ci95_high": float(ci.high),
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "mean_a": float(np.mean(a)),
        "std_seed_a": std_a,
        "std_combined_a": float(np.hypot(std_a, bootstrap_std_a)),
        "mean_b": float(np.mean(b)),
        "std_seed_b": std_b,
        "std_combined_b": float(np.hypot(std_b, bootstrap_std_b)),
        "diff_mean": float(contrast),
        "t_stat": float(res.statistic),
        "p_value": float(res.pvalue),
    }


def holm_bonferroni(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Apply Holm-Bonferroni step-down family-wise error correction across preregistered hypotheses.

    Ref: Holm (1979), Scandinavian Journal of Statistics 6(2), 65-70.
    """
    if not 0 < alpha < 1 or any(not 0 <= p <= 1 for p in p_values.values()):
        raise ValueError("Holm requires finite p-values in [0, 1] and alpha in (0, 1)")
    # NumPy scalar promotion can round alpha down to the dtype of p before
    # comparison. Use the same precision as the reported p-values throughout.
    # https://numpy.org/doc/stable/reference/arrays.promotion.html
    alpha = float(alpha)
    items = sorted(((name, float(p)) for name, p in p_values.items()), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    for rank, (name, p_raw) in enumerate(items):
        p_adj = min(1.0, max(running_max, p_raw * (m - rank)))
        running_max = p_adj
        adjusted[name] = {
            "p_raw": float(p_raw),
            "p_holm": float(p_adj),
            # The registered H1a and H4 rules explicitly fail at equality.
            "reject_null": bool(p_adj < alpha),
        }
    return adjusted
