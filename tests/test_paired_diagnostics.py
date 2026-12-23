"""Verify added descriptive intervals against independent calculations on the same rows."""

import numpy as np
import pytest


def test_readout_contrasts_match_scipy_paired_percentiles_and_keep_marginals():
    from scipy.stats import bootstrap
    from sklearn.metrics import r2_score

    from collider_ml.evaluation.probe_check import RESAMPLE, score_draws, score_intervals

    y = np.arange(30.) + 1e5
    a, b = y - np.sin(y), y - np.cos(y)
    truth, pred = np.column_stack((y, y)), np.column_stack((a, b))
    draws = score_draws(truth, pred, repeats=83)
    assert draws.shape == (83, 2)
    np.testing.assert_array_equal(np.quantile(draws, [.025, .975], axis=0).T, score_intervals(truth, pred, 83))
    result = bootstrap(
        (y, a, b), lambda u, v, w: r2_score(u, v)-r2_score(u, w),
        paired=True, vectorized=False, method="percentile", n_resamples=83, rng=np.random.default_rng(RESAMPLE),
    )
    np.testing.assert_allclose(draws[:, 0]-draws[:, 1], result.bootstrap_distribution, rtol=0, atol=1e-13)
    with pytest.raises(ValueError):
        score_draws(truth*0., pred, 2)


def test_validation_temperature_and_generator_streams_remain_fixed():
    from collider_ml.evaluation.evidence import bootstrap
    from collider_ml.evaluation.generator import STREAMS, evaluate
    from collider_ml.evaluation.qg_followup import pair_scores

    rng = np.random.default_rng(412)
    y, lengths = np.tile([0, 1], 40), rng.integers(10, 40, size=80)
    a, b = rng.normal(size=(2, len(y), 2))
    t = {"m4a": 1.56, "slim": .61}
    p = {"m4a": a, "slim": b}
    comparison, draws = pair_scores(y, a, b, t["m4a"], t["slim"], repeats=41)
    before = [bootstrap(y, z, t[key], 41, 42) for key, z in p.items()]
    for k in before[0]:
        np.testing.assert_array_equal(draws[k], before[0][k]-before[1][k])
    extra = {"brier", "ece_raw", "ece_temp_scaled"}
    assert draws.keys()-before[0].keys() == extra
    summary, packed = evaluate((y, p), {domain: (y, lengths, p) for domain in STREAMS}, t, repeats=41)
    assert summary["pythia"]["paired"]["intervals"] == comparison["paired"]
    for k in extra:
        np.testing.assert_array_equal(packed["pythia_m4a_"+k]-packed["pythia_slim_"+k], draws[k])
        assert summary["changes"]["paired"]["intervals"][k]["std"] > 0
        assert summary["changes"]["paired"]["intervals"][k]["estimate"] == 0


def test_double_boost_archive_requires_original_precision_and_complete_sweep():
    from collider_ml.evaluation.qg_diagnostics import double_boost
    from collider_ml.publication.data import RESULTS, read

    with np.load(RESULTS / "replay/M4a.npz") as data:
        raw = data["joint_double"]
    ref = read("replay/M4a")["boosts"]["joint_double"]
    details = double_boost(raw)
    for k in ("any_flips", "n", "gammas"):
        assert details[k] == ref[k]
    for wrong in (raw.astype("f4"), raw[:-1], raw[:, :-1], raw*np.nan):
        with pytest.raises(ValueError):
            double_boost(wrong)

def test_fixed_readouts_match_shared_denominator_and_both_original_marginals():
    from collider_ml.evaluation.paired_probes import compare
    from collider_ml.evaluation.probe_check import score_intervals

    y = np.arange(60.)
    a = y + np.cos(y)
    b = y - np.sin(y)*2
    inputs = {"x": {"mass-fixed": a}, "y": {"mass-fixed": b}}
    scores = {}
    for model, p in (("x", a), ("y", b)):
        q = score_intervals(y[:, None], p[:, None])[0]
        scores[model] = {"mass": {"n_test": len(y), "fixed": {
            "ci95": q, "estimate": 1.-np.sum((y-p)**2)/np.sum((y-y.mean())**2),
        }}}
    output = compare({"mass": y}, inputs, scores, [("x", "y"), ("y", "x")])
    point = output["x-y"]["mass"]
    assert point["estimate"] == pytest.approx((np.sum((y-b)**2)-np.sum((y-a)**2))/np.sum((y-y.mean())**2))
    assert point["ci95_low"] == pytest.approx(-output["y-x"]["mass"]["ci95_high"])
    assert point["left"] == scores["x"]["mass"]["fixed"]["estimate"]
    assert point["right"] == scores["y"]["mass"]["fixed"]["estimate"]
    with pytest.raises(ValueError):
        compare({"mass": y[:-1]}, inputs, scores, [("x", "y")])
    scores["x"]["mass"]["fixed"]["ci95"][0] -= .01
    with pytest.raises((AssertionError, ValueError)):
        compare({"mass": y}, inputs, scores, [("x", "y")])

def test_qg_readout_self_comparison_round_trip_and_changed_digest():
    """The same stored prediction on both sides must give zero in every paired draw."""
    from collider_ml.evaluation.control_records import check_numbers
    from collider_ml.evaluation.paired_probes import FOLDER, PREFIX, report

    with np.load(FOLDER/"M4a-predictions.npz") as data:
        estimates = {PREFIX+k: v for k, v in data.items()}
    result = report("qg_exp", estimates)
    assert all(r["estimate"] == r["std"] == 0 for r in result["pairs"]["M4a-slim"].values())
    check_numbers(result, result)
    with pytest.raises(ValueError):
        check_numbers(result, {**result, "inputs": {**result["inputs"], "M4a": "changed"}})

def test_report_keeps_every_reference_and_both_signs_on_the_same_jet_rows():
    from collider_ml.evaluation.paired_probes import verified
    from collider_ml.publication.paired_readouts import compact, full

    d = {"paired_readouts": verified(), "qg": {}}
    raw = d["paired_readouts"]["pairs"]
    report = full(d)
    assert len(raw) == 7
    for values in raw.values():
        assert len(values) == 14
        for row in values.values():
            assert f"{row['left']:.6f}" in report and f"{row['right']:.6f}" in report
            assert f"{row['estimate']:+.6f}" in report
    text = compact(d)
    assert "M2v3 (ours)" in text and "B2 (prior, widened here)" in text
    assert "FastJet" in text and "M4a" not in text
    assert "higher" in text.lower()
