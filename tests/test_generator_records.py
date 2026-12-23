"""A transport result must be tied to the same Pythia fit and the correct Herwig inputs."""

from copy import deepcopy

import numpy as np
import pytest


def test_replay_must_cover_every_row_and_both_scores():
    from collider_ml.evaluation.generator_records import check_replay
    from collider_ml.evaluation.reproduction import compare

    z = np.arange(10, dtype=np.float32).reshape(-1, 2)
    panels = {"val": "a", "test": "b"}
    raw = {"val_logits": z.copy(), "test_logits": z.copy()}
    record = {k: {**compare(z, z), "panel_sha256": v} for k, v in panels.items()}
    check_replay(record, raw, panels)
    for k, value in (("same_rows", 4), ("n", 4), ("panel_sha256", "a"), ("changed_decisions", 1)):
        altered = deepcopy(record)
        altered["test"][k] = value
        with pytest.raises(ValueError):
            check_replay(altered, raw, panels)
    # Adding a common offset leaves all probabilities and all decisions unchanged.
    with pytest.raises(ValueError):
        check_replay(record, {**raw, "val_logits": z+1}, panels)


def test_archived_m4a_replay_satisfies_reference_contract():
    from collider_ml.evaluation.generator_records import reference_replay

    report, original = reference_replay()
    for k in ("val", "test"):
        assert report[k]["same_rows"] == len(original[k+"_logits"]) == 200_000


def test_external_rows_require_panel_aligned_labels_and_finite_pair_of_outputs():
    from collider_ml.evaluation.generator_records import verify_external

    y = np.array([0, 1, 0, 1, 0])
    rows = np.arange(len(y))
    z = np.c_[y, -y].astype(np.float32)
    source = {"labels": y, "keep": rows != 2}
    arrays = dict(logits=z, indices=rows, labels=y, keep=source["keep"])
    verify_external(arrays, source)
    for k, value in (
        ("logits", z[:, 1]), ("labels", 1-y), ("indices", rows[::-1]), ("keep", rows != 1),
        ("indices", rows.astype(float)), ("logits", z*np.nan), ("logits", z.astype(np.float64)),
    ):
        with pytest.raises(ValueError):
            verify_external({**arrays, k: value}, source)
