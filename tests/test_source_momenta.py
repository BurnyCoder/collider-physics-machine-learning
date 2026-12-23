"""Partial matches must not equate missing truth or reuse a dropped earlier copy."""

import numpy as np
import pytest


def test_reorder_ties_missing_truth_and_no_background_group():
    from collider_ml.evaluation.source_momenta import identities, partial

    x = np.zeros((4, 5, 4), dtype="<f4")
    x[:] = [[4, 0, 0, 1], [6, 3, 4, 0], [8, 0, 5, 0], [1, 0, 0, 0], [0, 0, 0, 0]]
    x[1, 0, 3] = 2.
    x[2, 1, 3] = -0.
    x[3] = x[3, [0, 2, 1, 3, 4]]
    t = np.tile([172., 0., 0., 0.], (4, 1)).astype("<f4")
    t[2] = 0.
    y = np.array([0, 1, 1, 1])
    out = partial(x, t, y)
    assert out["wrong_lead"].all() and out["wrong_three"].all()
    assert out["nonzero_truth"].tolist() == [True, True, False, True]
    assert identities(out["truth"], out["available"]).tolist() == [-1, 1, -1, 1]
    assert identities(out["lead"]).tolist() == [0, 0, 0, 3]
    assert identities(out["three"]).tolist() == [0, 1, 0, 3]
    x[0, 2, 1] = np.inf
    with pytest.raises(ValueError):
        partial(x, t, y)


def test_combined_exclusions_compare_to_all_earlier_rows():
    from collider_ml.evaluation.source_momenta import counts, masks

    def ids(values):
        return np.array(values, dtype="i4")

    n = 8
    groups = {
        "full": ids([0, 1, 2, 3, 1, 5, 6, 7]),
        "truth": ids([-1, 1, 2, -1, 1, 2, -1, 7]),
        "three": ids([0, 1, 2, 3, 1, 5, 5, 7]),
        "lead": ids([0, 1, 2, 3, 1, 5, 5, 0]),
    }
    y = np.array([0, 1, 1, 0, 1, 1, 0, 1])
    sizes = [2, 2, 4]
    keep = masks(groups, y)
    # Row 5 matches a truth vector and row 6 still matches row 5 on its leading particles.
    assert [int(r.sum()) for r in keep.values()] == [7, 6, 5, 4]
    c = counts(groups["lead"], y, sizes, keep["full"])
    assert c["train_test"] == 2 and c["test_repeats"] == 1
    assert c["test_extra"] == 2 and c["conflicting_keys"] == 2
    assert counts(groups["truth"], y, sizes, keep["full"])["train_test"] == 1
    for invalid in [ids([1, 1, 2, 3, 1, 5, 5, 0]), ids([0, 1, 2, 3, 1, 5, 5, 6]), np.arange(n-1)]:
        with pytest.raises(ValueError):
            masks(dict(groups, lead=invalid), y)
    with pytest.raises(ValueError):
        masks(dict(groups, truth=np.arange(n)), y)


def test_new_panels_pair_disagreements_and_withhold_tiny_samples():
    from collider_ml.evaluation.source_momenta import score

    mask = np.array([True, True, True, True, False, False])
    y = np.tile([0, 1], 3)
    z = np.array([-1., 1., -2., 2., 1., -1.])
    logits = {"M2v3": z, "B2": -z}
    out = score(y, logits, mask)
    assert out["values"]["M2v3"]["roc_auc"] == 1.
    assert out["values"]["B2"]["accuracy"] == 0.
    assert out["paired"]["B2"]["estimate"] == pytest.approx(-1.5)
    assert out["paired"]["B2"]["se"] == pytest.approx(np.sqrt(.5*4)/4)
    mask[0] = False
    assert score(y, logits, mask) == {"class_counts": [1, 2]}
