"""Hand-computed class standardization and validation controls on matched inputs."""

import numpy as np
import pytest

from collider_ml.evaluation.overlap_loss import decompose, match_ids, profiles, slope, strata
from collider_ml.evaluation.overlap_records import check


def test_standardization_weights_original_classes_and_accounts_for_every_row():
    y = np.array([0]*6 + [1]*4)
    seen = np.array([True, True, False, False, False, False, True, True, False, False])
    loss = np.array([1., 1., 3., 3., 3., 3., 2., 2., 6., 6.])
    r = decompose(loss, y, seen)
    assert r["full"] == 3.
    assert r["matched"] == 1.5
    assert r["other"] == 4.
    assert r["standardized"] == pytest.approx(4.2)
    assert r["difference"] == pytest.approx(-1.2)
    assert [v["contribution"] for v in r["classes"]] == pytest.approx([-.4, -.8])
    neg = decompose(-loss, y, seen)
    assert neg["difference"] == -r["difference"]
    for bad in (seen.astype(float), ~y.astype(bool), seen[:-1]):
        with pytest.raises(ValueError):
            decompose(loss, y, bad)


def test_one_train_copy_per_group_and_only_first_validation_occurrence():
    # Two train rows for key zero. Singletons 2 and 3. Panel A contains repeats.
    train = np.array([0, 0, 2, 3, 4])
    val = np.array([2, 2, 5, 0, 3, 9])
    valid, matching, stats = match_ids(train, val, 5, np.array([5]))
    np.testing.assert_array_equal(valid, [0, 4])
    np.testing.assert_array_equal(matching, [2, 3])
    assert stats == {"shared": 4, "ambiguous": 1, "repeated": 1, "kept": 2, "b_matches": 0}
    with pytest.raises(ValueError):
        match_ids(train, val, 5, np.array([4]))


def test_absorb_both_input_and_fit_offsets_and_detect_no_variation():
    q = np.array([[0, 1, 0], [1, 1, 0], [1, 0, 1], [1, 0, 1]])
    p = .2 + .03*q + np.array([.01, -.02, .04]) + np.arange(4)[:, None]*.05
    assert slope(q, p) == pytest.approx(3.)
    assert slope(q, 1-p) == pytest.approx(-3.)
    assert slope(q, np.ones_like(p)) == pytest.approx(0.)
    assert slope(q[:1], p[:1]) is None
    assert slope(np.ones_like(q), p) is None
    with pytest.raises(ValueError):
        slope(q, p.T)


def test_stages_use_the_actual_order_and_also_include_never_seen_rows():
    ids = np.array([2, 1, 7, 4])
    order = np.array([5, 7, 1, 8])
    masks = strata(ids, order, 10)
    assert {k: ids[m].tolist() for k, m in masks.items()} == {
        "first": [7], "second": [1], "used": [1, 7], "unused": [2, 4],
    }
    with pytest.raises(ValueError):
        strata(ids, np.array([1, 3, 7, 1]), 10)


def test_mismatched_starts_and_changed_sensitivity_cannot_be_published():
    q = np.array([[0, 0, 1], [1, 1, 0], [1, 0, 1]])
    values = np.stack([np.full_like(q, .3, dtype=float), .1+.5*q])
    groups = {"used": np.array([True, True, True])}
    out = profiles(q, values, groups)
    assert out["used"]["states"][1]["estimate"] == pytest.approx(50.)
    check(out, profiles(q, values, groups))
    out["used"]["states"][1]["omit"][0] *= -1
    with pytest.raises(ValueError):
        check(out, profiles(q, values, groups))
    values[0, 0, 2] += .2
    with pytest.raises(ValueError, match="initial"):
        profiles(q, values, groups)
