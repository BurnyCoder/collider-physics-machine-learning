"""Numerical counterexamples for mass dependence and fixed-efficiency cuts."""

import numpy as np
import pytest

from collider_ml.evaluation.diagnostics import (
    compute_mass_sculpting_audit,
    unbiased_distance_correlation,
)


def test_dependence_is_scale_free_and_single_block_uncertainty_is_unknown():
    x = np.arange(60, dtype=float)
    tiny = unbiased_distance_correlation(1e-14 * x, x, block_size=20)
    assert tiny["dcorr"] == pytest.approx(1.0)
    assert unbiased_distance_correlation(x, x)["dcorr_se"] is None
    assert unbiased_distance_correlation(x * 0, x)["dcorr"] == 0


@pytest.mark.parametrize("case", ["missing", "nonfinite", "too_small", "no_blocks"])
def test_illegal_mass_pairs_and_jackknife_settings(case):
    x = np.arange(40, dtype=float)
    y = x.copy()
    kwargs = {}
    if case == "missing":
        y = np.r_[y, 42]
    elif case == "nonfinite":
        x[-1] = np.inf
    elif case == "too_small":
        kwargs["block_size"] = 3
    else:
        kwargs["max_blocks"] = 0
    with pytest.raises(ValueError):
        unbiased_distance_correlation(x, y, **kwargs)


def test_mass_window_ranking_remains_distinct_at_saturated_probabilities():
    # The window includes every jet. A sigmoid alone cannot distinguish +60 from +80.
    y = np.repeat([0, 1], 20)
    z = np.where(y, 80.0, 60.0)
    m = np.linspace(145, 190, len(y))
    info = compute_mass_sculpting_audit(y, z, m)
    assert info["qcd_pass_count_eps50"] == 0
    assert info["qcd_jsd_eps50"] is None
    assert info["mass_window_r50"] == 40  # numerical cap 2*n_neg at zero passing negatives
    with pytest.raises(ValueError):
        compute_mass_sculpting_audit(y + 0.25, z, m)
    with pytest.raises(ValueError):
        compute_mass_sculpting_audit(y, np.column_stack([z, z, z]), m)


def test_median_probability_cut_is_not_a_mean_log_odds_cut():
    # The median signal probability is 0.675. A mean-logit cut would instead
    # exceed 0.69 and incorrectly reject the first background example.
    y = np.array([0, 0, 1, 1])
    p = np.array([0.69, 0.6, 0.45, 0.9])
    z = np.log(p / (1 - p))
    report = compute_mass_sculpting_audit(y, z, np.array([100, 200, 190, 160]))
    assert report["qcd_pass_count_eps50"] == 1
    assert report["qcd_dcorr"] is None and report["qcd_dcorr_se"] is None


@pytest.mark.parametrize("label", [0, 1])
def test_single_class_keeps_window_count_without_reporting_rejection(label):
    """A missing class prevents a ROC calculation, never a count of the retained jets."""
    m = np.array([139, 140, 180, 210, 211])
    r = compute_mass_sculpting_audit(np.full(len(m), label), np.arange(len(m)), m)
    assert r["mass_window_n_jets"] == 3
    assert r["mass_window_r50"] is None and r["mass_window_r30"] is None


@pytest.mark.parametrize("field", [0, 2])
@pytest.mark.parametrize("kind", ["masked", "complex", "matrix"])
def test_mass_inputs_do_not_silently_discard_structure(field, kind):
    inputs = [np.array([0, 1, 0, 1]), np.arange(4), np.arange(150, 154)]
    x = inputs[field]
    inputs[field] = {"masked": np.ma.masked_array(x, mask=[1, 0, 0, 0]),
                     "complex": x + 1j, "matrix": x.reshape(2, 2)}[kind]
    with pytest.raises(ValueError):
        compute_mass_sculpting_audit(*inputs)


@pytest.mark.parametrize("shift,scale", [(1000.0, 0.02), (-1000.0, 0.02), (0.0, 1e-20)])
def test_probability_dependence_at_saturation(shift, scale):
    """Use a varying physical observable proportional to probability up to an affine change."""
    t = np.arange(60) * scale
    y = np.repeat([0, 1], 30)
    # For |z| near 1,000 the discarded term in this proportionality is smaller than
    # machine precision. Near 0 the linear term in the sigmoid dominates.
    m = np.exp(-np.sign(shift) * t) if shift else np.arange(60, dtype=float)
    info = compute_mass_sculpting_audit(y, shift + t, m, mass_window=None)
    assert info["qcd_dcorr"] == pytest.approx(1.0, abs=1e-10)
