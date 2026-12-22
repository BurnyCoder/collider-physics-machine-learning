"""Independent checks for the post hoc definition comparison on frozen representations."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from collider_ml.evaluation.probe_check import fastjet_observables, fixed_fits, score_intervals


def test_reference_never_sorts_away_missing_or_repeated_rows():
    values = np.array([[0, .2, .1, .05], [1, 0, 0, 0]])
    obs = fastjet_observables(values, 2)
    assert obs["kt_tau21"].tolist() == [0.5, 0]
    assert obs["kt_tau32"].tolist() == [0.5, 0]
    for malformed in (values[::-1], values[:1], values * np.nan, values[:, :3], values * -1):
        with pytest.raises(ValueError):
            fastjet_observables(malformed, 2)


def test_fixed_regression_uses_only_permitted_validation_targets_and_scaling():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(90, 8))
    test = rng.normal(size=(35, 8))
    keep = (np.arange(90) % 4) != 0
    kept = np.arange(35) < 30
    y = 8 * x[:60, 2] - x[:60, 0]
    original = fixed_fits(x, test, y, keep, kept)
    mask = keep[:len(y)]
    scaler = StandardScaler().fit(x[:len(y)][mask])
    perm = np.random.default_rng(20261222).permutation(mask.sum())
    for name, targets in (("fixed", y[mask]), ("permuted", y[mask][perm])):
        model = Ridge(alpha=1).fit(scaler.transform(x[:len(y)][mask]), targets)
        np.testing.assert_allclose(original[name], model.predict(scaler.transform(test[kept])))
    np.testing.assert_allclose(original["constant"], y[mask].mean())
    # Corrupt excluded validation data. No kept prediction should change.
    x[~keep] += 1e4
    x[len(y):] += 1e5
    y[~mask] += 1e6
    new = fixed_fits(x, test, y, keep, kept)
    for k in ("fixed", "permuted", "constant"):
        np.testing.assert_array_equal(original[k], new[k])


def test_bootstrap_coefficient_of_determination_matches_direct_sampling():
    rng = np.random.default_rng(11)
    y = rng.normal(size=(32, 3))
    pred = np.c_[y[:, 0], np.zeros(32), y[:, 2] * -1]
    result = score_intervals(y, pred, repeats=35)
    ids = np.random.default_rng(42).integers(32, size=(35, 32))
    direct = [r2_score(y[i], pred[i], multioutput="raw_values") for i in ids]
    np.testing.assert_allclose(result, np.quantile(direct, [.025, .975], axis=0).T, rtol=0, atol=1e-12)
    assert result[2, 1] < 0
    with pytest.raises(ValueError, match="undefined"):
        score_intervals(y * 0, pred, repeats=35)
    with pytest.raises(ValueError):
        score_intervals(y, pred[:-1], repeats=35)


def test_full_pipeline_retains_targets_and_ignores_test_truth_during_fit(monkeypatch):
    """Test a change to held-out truth separately from a change to a predictor."""
    from collider_ml.evaluation import probe_check as pc
    from collider_ml.evaluation.diagnostics import run_linear_probes

    monkeypatch.setattr(pc, "PREFIX", 64)
    monkeypatch.setattr(pc, "SUBSTRUCTURE", 32)
    rng = np.random.default_rng(42)
    obs, masks, design = {}, {}, {}
    for split in ("val", "test"):
        masks[split+"_keep"] = np.arange(64) % 4 != 0
        design[split] = rng.normal(size=(64, 3))
        for k in pc.TARGETS:
            obs[f"x-{split}-{k}"] = rng.normal(size=64 if k in pc.BASIC else 32)

    def verify():
        a, b = [{k: obs[f"x-{s}-{k}"] for k in pc.BASIC + pc.TAUS} for s in ("val", "test")]
        ref = run_linear_probes(design["val"], a, design["test"], b)
        p, _ = pc.predictions(design, "x", obs, masks, ref)
        return p, pc.scoring("x", obs, masks, p)

    predictions, scores = verify()
    assert set(scores) == set(pc.TARGETS)
    assert scores["tau32"]["n_test"] == 24
    assert scores["multiplicity"]["n_val"] == 48
    obs["x-test-tau32"] *= 2
    new, changed = verify()
    assert scores["tau32"] != changed["tau32"]
    assert scores["kt_tau32"] == changed["kt_tau32"]
    assert len(new) == len(predictions)
    for k in predictions:
        np.testing.assert_array_equal(new[k], predictions[k])


def test_summary_includes_both_definitions_and_negative_controls():
    """Source every displayed score, including poor readouts, from the matching row."""
    from collider_ml.publication.probes import interpretation

    rank = {"targets": {"tau32": {"spearman": 0.7, "n": 200}}}
    info = {"panels": {"top-test": rank, "qg_exp-test": rank}, "records": {}}
    assert "M2v3" not in interpretation(info)
    sample = {}
    for field, score in (("jet_mass", .86), ("tau32", .14), ("kt_tau32", -.02)):
        sample[field] = {
            "fixed": {"estimate": score}, "permuted": {"estimate": -.21},
            "constant": {"estimate": -.01}, "n_test": 199,
        }
    info["records"]["M2v3"] = {"scores": sample}
    summary = interpretation(info)
    for score in (".8600", ".1400", "-0.0200", "-0.2100", "-0.0100"):
        assert score in summary
