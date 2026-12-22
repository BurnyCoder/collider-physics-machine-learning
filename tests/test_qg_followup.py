"""Protect the comparison against swapped arms, partial panels and wrong checkpoints."""

import numpy as np
import pytest

from collider_ml.evaluation.qg_followup import (
    check_epochs,
    choose_winner,
    configuration,
    pair_scores,
    verify_inputs,
)


def test_original_config_is_intact_and_reused_with_a_distinct_id():
    cfg = configuration()
    assert cfg["model"]["type"] == "lgatr_slim"
    assert cfg["run_id"] == "qg_slim_followup_s42"
    assert not any(cfg["data"].get(k) for k in ("shuffle_labels", "shuffle_features", "shuffle_test_features"))
    assert cfg["training"]["max_steps"] == 100_000


def test_training_rejects_repeated_or_uncovered_rows():
    good = np.array([3, 0, 1, 2, 1, 2, 0, 3], dtype=np.uint32)
    assert check_epochs(good, 4, 8) == 2
    for bad in (good[:-1], good.astype(float), np.roll(good, 1), np.array([1]*8)):
        with pytest.raises(ValueError):
            check_epochs(bad, 4, 8)


def test_selection_recomputes_each_prefix_auc_with_earliest_tie():
    labels = np.tile([0, 1], 500)
    base = np.column_stack((np.zeros(len(labels)), labels)).astype("f4")
    better = base.copy()
    # Reverse exactly one positive-negative pair.
    base[0, 1], base[1, 1] = .6, .4
    states = np.stack((base, better, better))
    choice, aucs = choose_winner(labels, states, [2, 4, 6])
    assert choice == 4 and aucs == pytest.approx([1 - 1/250000, 1, 1])
    for bad in (states[:, :-1], states * np.nan, states[:2], states[:, :, :1]):
        with pytest.raises(ValueError):
            choose_winner(labels, bad, [2, 4, 6])


def test_a_changed_dataset_can_never_reach_the_new_fit():
    # The input manifest binds features and targets, including their order.
    from collider_ml.data.datasets import build_synthetic_top_dataset
    from collider_ml.pipeline import _panel_digest

    data = {"train_ds": build_synthetic_top_dataset(16, 5), "val_ds": build_synthetic_top_dataset(8, 8)}
    expected = {k: _panel_digest(data[k+"_ds"]) for k in ("train", "val")}
    verify_inputs(data, expected, fit_only=True)
    data["val_ds"].labels = 1 - data["val_ds"].labels
    with pytest.raises(ValueError):
        verify_inputs(data, expected, fit_only=True)
    data["val_ds"].labels = 1 - data["val_ds"].labels
    data["test_ds"] = data["val_ds"]
    with pytest.raises(ValueError):
        verify_inputs(data, expected, fit_only=True)


def test_qg_difference_and_class_signs_are_m4a_minus_baseline():
    y = np.array([0, 0, 0, 1, 1, 1])
    zero = np.zeros(6)
    main = np.column_stack((zero, [-1., -2, -3, 1, 2, 3]))
    baseline = np.column_stack((zero, [-1., 1, -3, 1, -1, 3]))
    report, draws = pair_scores(y, main, baseline, 1., 1., repeats=33)
    delta = report["paired"]
    assert report["m4a_only_correct"] == 2
    assert report["slim_only_correct"] == 0
    assert delta["accuracy"]["estimate"] == pytest.approx(1/3)
    assert delta["nll"]["estimate"] < 0 and delta["roc_auc"]["estimate"] > 0
    assert np.all(draws["nll"] <= 0)
    assert report["loss"]["estimate"] == pytest.approx(delta["nll"]["estimate"])
    assert report["loss"]["se"] == pytest.approx(
        -delta["nll"]["estimate"] / np.sqrt(2)
    )
    identical, draws = pair_scores(y, main, main, 1., 1., repeats=33)
    assert all(v["estimate"] == 0 for v in identical["paired"].values())
    assert all(np.all(v == 0) for v in draws.values())
