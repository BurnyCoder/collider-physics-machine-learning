"""Standard collider physics jet-tagging metrics, calibration, and statistical inference.

Global context:
    Implements the exact metrics used across `tagging-guide` (arXiv:2608.02735), `ParT`
    (arXiv:2202.03772), and `OmniLearned` (arXiv:2510.24066), plus the preregistered
    statistical testing suite (`reports/preregistration.md` §5):
      - Binary (Top, QG_exp): Accuracy, ROC AUC, R_50, R_30, NLL, Brier, raw ECE, and
        val-calibrated temperature-scaled ECE (fitted strictly on `val`, never `test`).
      - Multi-class (JetClass 10-class): Accuracy, macro OvO ROC AUC, and all 9 per-class
        background rejections vs. QCD (`R_50` and `R_99` for leptonic channels).
      - Paired stratified bootstrap 95% CIs (`B = 2000`) for single-seed and paired comparisons.
      - Two-sided Welch / paired t-tests and Holm-Bonferroni family-wise error control.

References:
    - Kasieczka et al. (2019), Top Tagging Reference, arXiv:1902.09914
    - Qu, Li, Qian (2022), ParT Table 2 (JetClass rejections), arXiv:2202.03772
    - Guo et al. (2017), Temperature Scaling & ECE, arXiv:1706.04599
    - Holm (1979), A Simple Sequentially Rejective Multiple Test Procedure, Scand. J. Stat.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

# Official JetClass 10-class ordering (Qu et al. 2022 / Weaver / OmniLearned)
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

# Signal efficiency targets per JetClass signal channel (ParT Table 2 convention)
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


def logits_to_probs_np(logits: np.ndarray) -> np.ndarray:
    """Convert raw 1-logit or C-logit NumPy array into probabilities `(N, C)` or `(N,)`."""
    arr = np.asarray(logits, dtype=np.float64)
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


def background_rejection_at_tpr(y_true: np.ndarray, y_score: np.ndarray, target_tpr: float) -> float:
    """Compute background rejection `R_{eps} = 1 / FPR(TPR = target_tpr)` without plateau bias (M1).

    Local explanation:
        Uses `searchsorted(tpr, target_tpr, side="left")` so exact `tpr == target_tpr` plateaus
        return the first (threshold-tight) FPR matching `omnilearned/metrics.py:29` rather than
        `np.interp`'s worst rightmost FPR, while interpolating linearly strictly between adjacent
        points when `target_tpr` falls between grid values.
    """
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(y_score, dtype=np.float64).reshape(-1)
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

    Ref: Guo et al. (2017), arXiv:1706.04599 Eq. (3).
    """
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim == 1:
        conf = np.where(p >= 0.5, p, 1.0 - p)
        pred = (p >= 0.5).astype(np.int64)
    else:
        pred = np.argmax(p, axis=-1)
        conf = np.max(p, axis=-1)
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

    Global context (Review Pass 1 M4):
        NEVER pass test logits to this function; fit `T` on `val` and apply `test_logits / T`
        when evaluating post-hoc calibration so calibration results have zero test leakage.
    """
    logits_t = torch.tensor(val_logits, dtype=torch.float64)
    y_t = torch.tensor(val_targets, dtype=torch.long).view(-1)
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
    """Convert 1-logit or 2-logit binary array into exact FP64 log-odds `z = l_1 - l_0` (avoids sigmoid saturation)."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 1 or arr.shape[-1] == 1:
        return arr.reshape(-1)
    return arr[:, 1] - arr[:, 0]


def compute_binary_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    temperature: float | None = None,
) -> dict[str, float]:
    """Compute complete binary jet-tagging metric suite (Top Tagging & QG_exp).

    Returns accuracy, ROC AUC, R_50, R_30, NLL, Brier score, raw ECE, and (if `temperature`
    fitted on `val` is provided) temperature-scaled NLL and ECE.
    """
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    arr = np.asarray(logits, dtype=np.float64)
    probs = logits_to_probs_np(arr)
    p_sig = probs if probs.ndim == 1 else probs[:, 1]
    p_clip = np.clip(p_sig, 1e-12, 1.0 - 1e-12)
    # Rank strictly on FP64 log-odds so extreme |z| > 36.7 never saturates sigmoid to exact 1.0 ties
    log_odds = logits_to_log_odds_np(arr)

    acc = float(np.mean((log_odds >= 0.0).astype(np.int64) == y))
    auc = float(roc_auc_score(y, log_odds))
    r50 = background_rejection_at_tpr(y, log_odds, 0.50)
    r30 = background_rejection_at_tpr(y, log_odds, 0.30)
    nll = float(-np.mean(y * np.log(p_clip) + (1 - y) * np.log(1.0 - p_clip)))
    brier = float(np.mean((p_sig - y) ** 2))
    ece_raw = compute_ece(y, p_sig, n_bins=15)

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
        scaled_probs = logits_to_probs_np(arr / float(temperature))
        p_cal = scaled_probs if scaled_probs.ndim == 1 else scaled_probs[:, 1]
        p_cal_clip = np.clip(p_cal, 1e-12, 1.0 - 1e-12)
        out["val_temperature"] = float(temperature)
        out["nll_temp_scaled"] = float(-np.mean(y * np.log(p_cal_clip) + (1 - y) * np.log(1.0 - p_cal_clip)))
        out["ece_temp_scaled"] = compute_ece(y, p_cal, n_bins=15)
    return out


def compute_multiclass_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    class_names: tuple[str, ...] = JETCLASS_CLASSES,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Compute JetClass 10-class metrics (Accuracy, macro OvO AUC, 9 per-class rejections vs QCD).

    Ref: Qu, Li, Qian (2022) ParT Table 2, arXiv:2202.03772.
    """
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    arr = np.asarray(logits, dtype=np.float64)
    probs = logits_to_probs_np(arr)
    preds = np.argmax(probs, axis=-1)

    acc = float(np.mean(preds == y))
    # Macro One-vs-One ROC AUC (official JetClass convention)
    present_classes = np.unique(y)
    if len(present_classes) == probs.shape[1]:
        macro_ovo_auc = float(roc_auc_score(y, probs, multi_class="ovo", average="macro"))
    else:
        macro_ovo_auc = float("nan")

    p_true = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    nll = float(-np.mean(np.log(p_true)))
    ece_raw = compute_ece(y, probs, n_bins=15)

    # Compute per-signal rejection vs QCD (class 0) using standard likelihood ratio p_c / (p_c + p_0)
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
        denom = np.clip(probs[both, idx] + probs[both, 0], 1e-12, None)
        score = probs[both, idx] / denom
        eff = JETCLASS_EFF_TARGETS.get(cname, 0.50)
        rejections[f"r_{cname}"] = background_rejection_at_tpr(y_bin, score, eff)

    valid_rejs = [v for v in rejections.values() if np.isfinite(v)]
    out: dict[str, Any] = {
        "accuracy": acc,
        "macro_ovo_auc": macro_ovo_auc,
        "nll": nll,
        "ece_raw": ece_raw,
        "mean_log_rejection": float(np.mean(np.log(valid_rejs))) if valid_rejs else float("nan"),
        "per_class_rejections": rejections,
    }
    if temperature is not None:
        cal_probs = logits_to_probs_np(arr / float(temperature))
        p_cal_true = np.clip(cal_probs[np.arange(len(y)), y], 1e-12, 1.0)
        out["val_temperature"] = float(temperature)
        out["nll_temp_scaled"] = float(-np.mean(np.log(p_cal_true)))
        out["ece_temp_scaled"] = compute_ece(y, cal_probs, n_bins=15)
    return out


def stratified_bootstrap_binary(
    y_true: np.ndarray,
    logits_a: np.ndarray,
    logits_b: np.ndarray | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute stratified bootstrap 95% CIs (and paired differences if `logits_b` is given).

    Global context (Review Pass 1 C5):
        Resamples signal and background jets separately to preserve exact class balance. When
        `logits_b` is supplied, both models share the exact same bootstrap jet indices so
        paired CIs for `Delta R_30`, `Delta R_50`, and `Delta AUC` cancel test-set variance.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    sa = logits_to_log_odds_np(logits_a)
    sb: np.ndarray | None = logits_to_log_odds_np(logits_b) if logits_b is not None else None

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
        """Pre-sort scores ONCE into unique descending tie-buckets for O(N) bincount ROC evaluation (Review Pass 6 m4)."""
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
        """Exact tie-preserving R30, R50, ROC AUC, and accuracy via O(N) bincount (~20x faster than re-sorting)."""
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
) -> dict[str, float]:
    """Run two-sided paired or Welch t-test across `n` seeds and report combined uncertainty.

    Global context (Review Pass 1 C4):
        Replaces impossible permutation tests at n=5 with exact two-sided t-tests plus
        combined uncertainty `sqrt(sigma_seed^2 + sigma_boot^2)`.
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Need at least 2 seeds per arm for multi-seed significance testing.")

    if paired and len(a) == len(b):
        res = stats.ttest_rel(a, b, alternative="two-sided")
        test_name = "paired_t"
    else:
        res = stats.ttest_ind(a, b, equal_var=False, alternative="two-sided")
        test_name = "welch_t"

    std_a = float(np.std(a, ddof=1))
    std_b = float(np.std(b, ddof=1))
    return {
        "test": test_name,
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "mean_a": float(np.mean(a)),
        "std_seed_a": std_a,
        "std_combined_a": float(np.hypot(std_a, bootstrap_std_a)),
        "mean_b": float(np.mean(b)),
        "std_seed_b": std_b,
        "std_combined_b": float(np.hypot(std_b, bootstrap_std_b)),
        "diff_mean": float(np.mean(a) - np.mean(b)),
        "t_stat": float(res.statistic),
        "p_value": float(res.pvalue),
    }


def holm_bonferroni(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Apply Holm-Bonferroni step-down family-wise error correction across preregistered hypotheses.

    Ref: Holm (1979), Scandinavian Journal of Statistics 6(2), 65-70.
    """
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    for rank, (name, p_raw) in enumerate(items):
        p_adj = min(1.0, max(running_max, p_raw * (m - rank)))
        running_max = p_adj
        adjusted[name] = {
            "p_raw": float(p_raw),
            "p_holm": float(p_adj),
            "reject_null": bool(p_adj < alpha),
        }
    return adjusted
