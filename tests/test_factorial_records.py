"""Try to substitute a panel, recipe, starting state or preferred time point."""

import copy

import numpy as np
import pytest


def test_reject_reordered_or_relabelled_optimization_batches():
    from collider_ml.evaluation.factorial_records import trace

    y = np.array([0, 0, 1, 0, 1, 1])
    order = np.array([2, 1, 0, 5], dtype=np.uint32)
    source = trace(order, y)
    assert source["n"] == len(order)
    assert source["class_counts"] == [2, 2]
    assert trace(order[::-1], y)["order_sha256"] != source["order_sha256"]
    assert trace(order, 1-y)["targets_sha256"] != source["targets_sha256"]
    for wrong in [np.array([2, 2]), np.array([-1]), np.array([6]), order / 2]:
        with pytest.raises(ValueError):
            trace(wrong, y)


def test_matching_requires_same_initialization_order_and_validation_inputs():
    from collider_ml.evaluation.factorial_records import compare_initial

    info = {"initial_state": "a", "trace": {"a": 2}, "inputs_sha256": "b",
            "params": 50, "trainable": 49, "gpu": "x", "torch": "test", "cuda": "test",
            "rng_sha256": "rng", "software_sha256": "code", "numpy": "test", "system": "test"}
    logits = np.array([[-1., 1.]])
    compare_initial(info, logits, copy.deepcopy(info), logits.copy())
    for k in info:
        with pytest.raises(ValueError):
            compare_initial(info, logits, {**info, k: "changed"}, logits)
    with pytest.raises(ValueError):
        compare_initial(info, logits, info, np.nextafter(logits, 0.))


def test_seed_blocks_must_change_random_draws_and_preserve_implementation():
    """A copied start must not supply a second independent sign for the sign test."""
    from collider_ml.evaluation.factorial_records import check_new_block

    first = {
        "software_sha256": "abc", "gpu": "gpu", "numpy": "np", "torch": "pt", "cuda": "cu",
        "system": "sys", "inputs_sha256": "rows", "params": 50, "trainable": 49,
        "initial_state": "weights1", "rng_sha256": "rng1", "trace": {"order_sha256": "order1"},
    }

    def fresh(i):
        return {**first, "initial_state": f"weights{i}", "rng_sha256": f"rng{i}",
                "trace": {"order_sha256": f"order{i}"}, "code": f"release{i}"}

    prior = [first, fresh(2)]
    check_new_block(prior, fresh(3))
    for k in first:
        wrong = first[k] if k in {"initial_state", "rng_sha256", "trace"} else "changed"
        with pytest.raises(ValueError):
            check_new_block(prior, {**fresh(3), k: wrong})
    with pytest.raises(ValueError):
        check_new_block(prior, fresh(2))


def test_endpoint_includes_all_rows_and_no_additional_selection():
    from collider_ml.evaluation.factorial_records import check_panel

    y = np.array([0, 1, 1, 0])
    ids = np.array([15, 17, 18, 19])
    logits = np.array([[0, -1], [1, 2], [0, 0], [1, 1]], dtype="f4")
    data = {"targets": y, "indices": ids, "logits": logits}
    values, losses = check_panel(data, y, ids)
    assert values["accuracy"] == .75
    assert values["roc_auc"] == .875
    assert values["nll"] == pytest.approx((np.log(2)+np.log1p(np.exp(-1)))/2)
    assert losses.shape == y.shape
    for key, wrong in [
        ("indices", ids[::-1]), ("targets", 1-y), ("logits", logits[1:]),
        ("logits", logits.astype(float)), ("logits", np.full_like(logits, np.nan)),
    ]:
        with pytest.raises(ValueError):
            check_panel({**data, key: wrong}, y, ids)


def test_detect_compressed_learning_rate_and_validation_peeking():
    from math import cos, pi

    from collider_ml.evaluation.factorial import config
    from collider_ml.evaluation.factorial_records import check_history

    cfg = config(1)
    values = dict(accuracy=.87, roc_auc=.96, nll=.22, r50=60., r30=200., ece_raw=.05)
    log = []
    for step in (1, *range(200, 2501, 200), 2500):
        ratio = step/1000 if step <= 1000 else .505 + .495*cos(pi*(step-1001)/99000)
        log.append(dict(step=step, epoch=1, lr=5e-4*ratio, loss_total=.3, loss_ce=.3, grad_norm=1.))
    val = dict(step=2500, val_n=32000, val_loss=.22, val_accuracy=.87,
               val_roc_auc=.96, val_r50=60., val_r30=200., val_ece_raw=.05)
    check_history(log+[val], cfg, values)
    for wrong in [
        log+[{**val, "step": 2499}], log+[{**val, "val_loss": .21}],
        log+[{**val, "val_loss": float("nan")}],
        log+[{**val, "val_n": 31999}], log+[val, val], log[1:]+[val],
        log[:-1]+[{**log[-1], "lr": 5e-6}, val],
        [{**log[0], "grad_norm": float("inf")}, *log[1:], val],
    ]:
        with pytest.raises(ValueError):
            check_history(wrong, cfg, values)
