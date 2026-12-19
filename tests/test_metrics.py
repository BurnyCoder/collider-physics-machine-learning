"""Tests for metrics, val-only temperature scaling, bootstrap CIs, Holm-Bonferroni, and mass audit."""

from __future__ import annotations

import numpy as np
import torch

from collider_ml.evaluation.diagnostics import (
    compute_mass_sculpting_audit,
    unbiased_distance_correlation,
)
from collider_ml.evaluation.metrics import (
    compute_binary_metrics,
    compute_multiclass_metrics,
    fit_temperature_scaling,
    holm_bonferroni,
    multi_seed_comparison,
    stratified_bootstrap_binary,
)
from collider_ml.training.losses import CompositeJetLoss


def test_binary_metrics_and_temperature_scaling() -> None:
    """Verify binary metric formulas, finite R50/R30, and val-fitted temperature calibration."""
    rng = np.random.default_rng(0)
    y = np.concatenate([np.zeros(500, dtype=np.int64), np.ones(500, dtype=np.int64)])
    # Overconfident logits (scale 10x -> true Bayes optimal T ~ 2.5) so temperature scaling improves NLL
    base_score = np.where(y == 1, rng.normal(2.0, 1.0, size=1000), rng.normal(-2.0, 1.0, size=1000))
    logits = np.stack([-5.0 * base_score, 5.0 * base_score], axis=-1)

    temp = fit_temperature_scaling(logits, y)
    assert temp > 1.2, f"Expected T > 1.2 for overconfident logits, got {temp}"

    m = compute_binary_metrics(y, logits, temperature=temp)
    assert 0.90 < m["roc_auc"] <= 1.0
    assert m["r30"] >= m["r50"] > 10.0
    assert m["nll_temp_scaled"] < m["nll"]


def test_multiclass_jetclass_metrics() -> None:
    """Verify 10-class macro OvO AUC and 9 per-class rejections vs. QCD."""
    rng = np.random.default_rng(1)
    y = np.repeat(np.arange(10, dtype=np.int64), 40)
    logits = rng.normal(0.0, 1.0, size=(400, 10))
    logits[np.arange(400), y] += 3.0
    m = compute_multiclass_metrics(y, logits)
    assert m["accuracy"] > 0.85
    assert m["macro_ovo_auc"] > 0.95
    assert len(m["per_class_rejections"]) == 9


def test_paired_bootstrap_and_holm_bonferroni() -> None:
    """Verify paired bootstrap detects strictly better model and Holm-Bonferroni adjusts correctly."""
    rng = np.random.default_rng(42)
    y = np.concatenate([np.zeros(200, dtype=np.int64), np.ones(200, dtype=np.int64)])
    sa = np.where(y == 1, rng.normal(2.2, 1.0, 400), rng.normal(-2.2, 1.0, 400))
    sb = np.where(y == 1, rng.normal(1.2, 1.0, 400), rng.normal(-1.2, 1.0, 400))

    boot = stratified_bootstrap_binary(y, sa, sb, n_bootstrap=200, seed=42)
    assert boot["paired_diff_a_minus_b"]["roc_auc"]["ci95_low"] > 0.0

    t_res = multi_seed_comparison([2500, 2520, 2490, 2510, 2505], [2250, 2270, 2240, 2260, 2255], paired=True)
    assert t_res["p_value"] < 1e-4

    hb = holm_bonferroni({"H1": 0.001, "H2": 0.02, "H3": 0.40}, alpha=0.05)
    assert hb["H1"]["reject_null"] is True and abs(hb["H1"]["p_holm"] - 0.003) < 1e-9
    assert hb["H2"]["reject_null"] is True and abs(hb["H2"]["p_holm"] - 0.04) < 1e-9
    assert hb["H3"]["reject_null"] is False


def test_stratified_bootstrap_constant_predictor_auc_half() -> None:
    """Verify tie-collapsing in `stratified_bootstrap_binary` gives AUC=0.50 on constant logits (Review Pass 3 C2)."""
    y = np.concatenate([np.zeros(400, dtype=np.int64), np.ones(400, dtype=np.int64)])
    const_logits = np.zeros((800, 2), dtype=np.float32)

    direct = compute_binary_metrics(y, const_logits)
    boot = stratified_bootstrap_binary(y, const_logits, n_bootstrap=100, seed=7)

    assert abs(direct["roc_auc"] - 0.5) < 1e-12
    assert abs(boot["model_a"]["roc_auc"]["mean"] - 0.5) < 1e-12
    assert abs(boot["model_a"]["roc_auc"]["ci95_low"] - 0.5) < 1e-12
    assert abs(boot["model_a"]["roc_auc"]["ci95_high"] - 0.5) < 1e-12
    # At constant score, linear-interpolated ROC gives FPR=TPR=0.5 -> R50=2.0 and FPR=TPR=0.3 -> R30=1/0.3
    assert abs(boot["model_a"]["r50"]["mean"] - direct["r50"]) < 1e-6
    assert abs(boot["model_a"]["r30"]["mean"] - direct["r30"]) < 1e-6


def test_dcorr_and_mass_sculpting_audit() -> None:
    """Verify unbiased DCorr distinguishes independent vs. correlated mass sculpting."""
    rng = np.random.default_rng(7)
    mass = rng.normal(100.0, 30.0, size=600)
    indep_score = rng.uniform(0.0, 1.0, size=600)
    corr_score = 0.01 * mass + rng.normal(0.0, 0.05, size=600)

    d_ind = unbiased_distance_correlation(indep_score, mass, block_size=300, max_blocks=2)
    d_cor = unbiased_distance_correlation(corr_score, mass, block_size=300, max_blocks=2)
    assert d_ind["dcorr"] < 0.15
    assert d_cor["dcorr"] > 0.85

    y = np.concatenate([np.zeros(300, dtype=np.int64), np.ones(300, dtype=np.int64)])
    m_all = np.concatenate([rng.normal(90.0, 40.0, 300), rng.normal(173.0, 15.0, 300)])
    logits = np.where(y == 1, 0.8, -0.8) + rng.normal(0.0, 1.0, 600)
    audit = compute_mass_sculpting_audit(y, logits, m_all)
    assert 0.0 <= audit["qcd_jsd_eps50"] <= 1.0
    assert audit["mass_window_r50"] > 1.0


def test_smooth_partial_auc_loss_differentiable_and_finite() -> None:
    """Verify SmoothPartialAUCLoss and CompositeJetLoss produce finite losses and nonzero grads."""
    logits = torch.randn(32, 2, requires_grad=True)
    targets = torch.randint(0, 2, (32,))
    loss_fn = CompositeJetLoss(num_classes=2, pauc_weight=0.3, pauc_tau=0.25)
    total, parts = loss_fn(logits, targets)
    assert torch.isfinite(total)
    assert "loss_pauc" in parts
    total.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum().item() > 0.0
