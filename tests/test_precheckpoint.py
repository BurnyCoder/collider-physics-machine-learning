"""Guard the comparison of the interrupted QG prefix with its exact reconstruction."""

from copy import deepcopy

import pytest


def test_recovery_checks_every_logged_field_and_independent_identity():
    from collider_ml.evaluation.prefix import check_recovery

    old, replayed = fixture()
    report = check_recovery(old, replayed)
    assert report["last"] == 2 and report["rows"] == 2
    assert report["interrupted_seconds"] == 4.
    for field in ("step", "epoch", "lr", "grad_norm", "loss_total", "loss_ce",
                  "sigma_v_median", "sigma_s_median", "irrep_spectral_ratio"):
        changed = deepcopy(replayed)
        changed["history"][1][field] += 1e-8
        with pytest.raises(ValueError):
            check_recovery(old, changed)
    for field in ("code", "initial_state", "inputs", "gpu", "config"):
        with pytest.raises(ValueError):
            check_recovery(old, {**replayed, field: None})
    with pytest.raises(ValueError):
        check_recovery(old, replayed, first_state=b"changed")
    with pytest.raises(ValueError):
        check_recovery(old, {**replayed, "history": replayed["history"][:1]})


def fixture():
    """Use one later observation, differing elapsed times and a known first sampler state."""
    from hashlib import sha256

    source = {"code": "commit", "config": {"training": {"log_interval_steps": 2, "val_interval_steps": 6}},
              "inputs": "qg", "gpu": "gpu", "initial_state": "weights"}
    rows = [{"step": i, "epoch": 1, "lr": i/10, "grad_norm": i, "loss_ce": 1/i, "loss_total": 1/i,
             "sigma_v_median": .2, "sigma_s_median": .3, "irrep_spectral_ratio": 2/3,
             "elapsed_sec": i*2.} for i in (1, 2, 4)]
    old = {"source": source, "interrupted_history": rows[:2], "epoch1_sha256": sha256(b"start").hexdigest()}
    return old, {**source, "history": [dict(row, elapsed_sec=row["step"]) for row in rows]}


@pytest.mark.parametrize("change", ["duplicate", "hole", "validation", "nonfinite", "outside"])
def test_selection_or_missing_steps_cannot_be_hidden(change):
    from collider_ml.evaluation.prefix import check_recovery

    old, replayed = fixture()
    rows = old["interrupted_history"]
    if change == "duplicate":
        rows[1]["step"] = 1
    elif change == "hole":
        rows[0]["step"] = 2
    elif change == "validation":
        rows[1]["val_roc_auc"] = .9
    elif change == "nonfinite":
        rows[1]["loss_total"] = float("nan")
    else:
        rows[1]["step"] = 6
    replayed["history"] = rows
    with pytest.raises(ValueError):
        check_recovery(old, replayed, first_state=b"start")
