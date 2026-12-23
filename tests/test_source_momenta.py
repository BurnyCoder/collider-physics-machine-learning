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



def test_distance_recovery_rejects_mismatched_metadata():
    from collider_ml.evaluation.source_momenta import OBSERVATIONS
    from collider_ml.evaluation.source_records import restore

    y = np.array([0, 1, 0, 1])
    data = {k: np.zeros(4, dtype=bool) for k in OBSERVATIONS}
    data.update(available=y.astype(bool), nonzero_truth=y.astype(bool), ttv=y)
    data.update({k: np.array([0, 0, 2, 2], dtype="<i4") for k in ("lead", "three", "full")})
    data["truth"] = np.array([-1, 0, -1, 2], dtype="<i4")
    groups = restore(data, y)
    assert groups["truth"].tolist() == [-1, 1, -1, 1]
    assert groups["lead"].tolist() == [0, 1, 0, 1]
    for change in (
        dict(lead=np.array([0, 0, 1, 4], dtype="<i4")),
        dict(available=np.ones(4, dtype=bool)), dict(wrong_lead=y.astype(bool)),
        dict(ttv=np.zeros(4)), dict(extra=y), dict(nonzero_truth=np.zeros(4, dtype=bool)),
    ):
        with pytest.raises(ValueError):
            restore({**data, **change}, y)



def test_new_repetitions_are_assigned_to_the_first_matching_file():
    from collider_ml.evaluation.source_records import first_seen

    sizes = [4, 3, 5]
    # The first three new test matches originate in different files. The fourth
    # matched row was already excluded by the exact jet criterion.
    truth = np.array([0, -1, 0, 0, 0, 0, 1, 0, 4, 7, 3, 8])
    full = np.zeros(12, dtype=int)
    full[11] = 8
    stats = first_seen(full, truth, sizes)
    assert stats["origins"]["test"] == {"train": 1, "val": 1, "test": 1}
    assert stats["origins"]["val"] == {"train": 0, "val": 1, "test": 0}
    assert stats["max_group"] == 2 and stats["distinct"] == 6



def test_public_scores_distinguish_new_masks_without_imputing_temperature():
    import runpy

    from collider_ml.publication.data import METRICS, ROOT, read

    fun = runpy.run_path(ROOT/"scripts/publish_study.py")["top_sensitivity_rows"]
    report = read("_source_overlap")
    rows = fun(report)
    assert len(rows) == 15
    for arm in ("truth", "three", "lead"):
        subset = report["panels"][arm]
        selected = [r for r in rows if r[3] == "filtered_"+arm]
        assert {r[0] for r in selected} == set(subset["values"])
        for name, run, task, _, n, *values in selected:
            assert run.startswith("t1_") and task == "top" and n == sum(subset["class_counts"])
            assert dict(zip(METRICS, values, strict=True)) == {
                **subset["values"][name], "nll_temp_scaled": None,
            }
