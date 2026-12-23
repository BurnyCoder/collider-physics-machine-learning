"""Cross-check a secondary result without trusting its own reported value."""

import numpy as np
import pytest


def test_recover_both_boost_interventions_and_detect_row_substitution():
    from collider_ml.evaluation.qg_diagnostics import check_boosts
    from collider_ml.evaluation.qg_followup import REFERENCE
    from collider_ml.publication.data import RESULTS, read

    sweep = read(REFERENCE)["boost_sweep"]
    y = np.load(RESULTS/"frozen/qg_exp.npz")["test_y"]
    with np.load(RESULTS/"replay/M4a.npz") as data:
        raw = {k: data[k] for k in sweep}
    details = check_boosts(sweep, raw, y)
    assert details["joint_spurions"]["any_flips"] == 0
    assert details["fixed_lab_spurions"]["any_flips"] > 0
    with pytest.raises((AssertionError, ValueError)):
        check_boosts(sweep, raw, 1-y)
    raw["joint_spurions"][-1, 0, 0] += 10
    with pytest.raises((AssertionError, ValueError)):
        check_boosts(sweep, raw, y)


def test_single_model_bootstrap_must_agree_with_the_paired_draws():
    from collider_ml.evaluation.evidence import bootstrap
    from collider_ml.evaluation.metrics import stratified_bootstrap_binary
    from collider_ml.evaluation.qg_diagnostics import check_marginal

    y = np.arange(60) % 2
    z = np.random.default_rng(42).standard_normal((len(y), 2))
    draws = bootstrap(y, z, 1., 31, 42)
    saved = stratified_bootstrap_binary(y, z, n_bootstrap=31, seed=42)
    check_marginal(draws, saved)
    with pytest.raises((ValueError, AssertionError)):
        check_marginal(draws, {**saved, "n_bootstrap": 30})
    saved["model_a"]["roc_auc"]["ci95_low"] += .001
    with pytest.raises((ValueError, AssertionError)):
        check_marginal(draws, saved)


def test_store_each_boost_once_with_its_actual_source_order():
    """Catch a length sort silently replacing the claimed canonical test prefix."""
    import torch

    from collider_ml.data.datasets import JetCollator, build_synthetic_top_dataset
    from collider_ml.pipeline import run_lorentz_boost_sweep

    class TestNetwork(torch.nn.Module):
        def forward(self, fourmomenta, scalars, mask, is_spurion):
            energy = (fourmomenta[..., 0]*mask).sum(dim=-1) / 1000
            return torch.stack([energy, energy*2], dim=-1)

    ds = build_synthetic_top_dataset(n_jets=16, seed=13)
    ds.labels[:] = np.arange(len(ds)) % 2
    batch = JetCollator()([ds[i] for i in range(len(ds))])
    saved = []
    observed = run_lorentz_boost_sweep(TestNetwork(), [batch], torch.device("cpu"), keep_logits=saved)
    assert len(saved) == len(observed) == 5
    assert all(x.shape == (len(ds), 2) for x in saved)
    assert not np.array_equal(saved[0], saved[-1])
    batch["indices"] = batch["indices"].flip(0)
    with pytest.raises(AssertionError):
        run_lorentz_boost_sweep(TestNetwork(), [batch], torch.device("cpu"), keep_logits=[])
