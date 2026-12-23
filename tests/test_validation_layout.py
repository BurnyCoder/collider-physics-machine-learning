"""Controlled validation layouts, row-slot effects and preservation of the four physical inputs."""

import numpy as np
import pytest
import torch

from collider_ml.data.datasets import JetCollator, JetSample
from collider_ml.evaluation.layout import (
    BATCH,
    CATEGORIES,
    batch_layout,
    categories,
    changes,
    four_shapes,
    repeated_batch,
    select,
    slot_contrasts,
)


def test_one_requested_feature_changes_the_whole_batch_shape():
    """Only direct feature extraction bypasses the static graph for short jets."""
    x = np.tile([7, 19, 34, 20], BATCH)
    a = batch_layout(x, 0)
    b = batch_layout(x, 1)
    assert a.shape == (len(x), 3)
    assert (a[:4] == [[7, 32, 0], [19, 32, 0], [34, 48, 0], [20, 32, 0]]).all()
    np.testing.assert_array_equal(b[::4, 1], 16)
    np.testing.assert_array_equal(a[x != 7], b[x != 7])
    np.testing.assert_array_equal(b[::4, 2], np.arange(BATCH))
    with pytest.raises(ValueError):
        batch_layout(x[:-1], 1)


def test_distinguish_reference_move_from_changed_length_in_both_directions():
    pre = np.array([[24, 32, 3], [24, 32, 3], [20, 32, 3], [37, 48, 3], [48, 64, 3]])
    post = np.array([[24, 32, 4], [25, 32, 3], [20, 24, 3], [37, 40, 4], [28, 32, 5]])
    np.testing.assert_array_equal(categories(pre, post), np.arange(len(CATEGORIES)))
    assert four_shapes(pre[-1], post[-1]) == ((48, 64), (48, 64), (28, 64), (28, 32))
    assert four_shapes(post[-1], pre[-1]) == ((28, 32), (28, 64), (48, 64), (48, 64))


def test_large_changes_first_and_controls_are_reproducible():
    g = np.repeat(np.arange(len(CATEGORIES)), 50)
    delta = np.zeros(len(g))
    delta[49::50] = -.05
    selected = select(g, delta)
    np.testing.assert_array_equal(selected, select(g, -delta))
    assert len(np.unique(selected)) == len(CATEGORIES) * 32
    for i in range(len(CATEGORIES)):
        picks = selected[g[selected] == i] - 50*i
        np.testing.assert_array_equal(picks[:16], [49, *range(15)])


def test_only_physical_tokens_and_references_survive_layout_change():
    sample = JetSample(np.arange(16, dtype=np.float32).reshape(4, 4), np.ones((4, 6), 'f'), 1, 25)
    collate = JetCollator(include_spurions=True, auxiliary_scalars="none", pad_to_multiple_of=8)
    base = collate([sample])
    for dtype in (torch.float32, torch.float64):
        batch = repeated_batch(base, 8, 24, "cpu", dtype)
        assert set(batch) == {"scalars", "mask", "is_spurion", "fourmomenta"}
        assert batch["mask"].shape == (BATCH, 24)
        assert torch.all(batch["mask"].sum(1) == 7)
        assert torch.all(batch["is_spurion"][:, 8:11])
        assert torch.all(batch["is_spurion"].sum(1) == 3)
        for k, tensor in batch.items():
            kept = base[k][base["mask"]].to(tensor.dtype)
            assert torch.equal(tensor[batch["mask"]], kept.repeat(BATCH, *([1]*(kept.ndim-1))))
            assert not tensor[~batch["mask"]].any()
        assert batch["scalars"].dtype == dtype
    for ref, total in ((3, 32), (30, 32)):
        with pytest.raises(ValueError):
            repeated_batch(base, ref, total, "cpu", torch.float32)


def test_slot_effects_and_class_flips_are_observed_even_when_a_mean_cancels():
    logits = np.zeros((2, 4, BATCH, 2))
    logits[0, :, 3, 1] = -1
    logits[1, 2:, :, 1] = -2
    before, after = np.array([3, 5]), np.array([4, 6])
    effects = slot_contrasts(logits, before, after)
    assert effects["complete"]["flips"] == 2
    assert effects["slot"]["flips"] == effects["move"]["flips"] == 1
    assert effects["extend"]["changed"] == effects["shrink"]["changed"] == 0
    assert effects["slot_range"] == pytest.approx(.5 - 1/(1+np.e))
    # Common-mode logit shifts are real bit differences despite identical probabilities.
    gap = changes(np.ones((3, 2)), np.zeros((3, 2)))
    assert gap["changed"] == 3 and gap["maximum"] == 0
    with pytest.raises(ValueError):
        changes(np.ones((1, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError):
        changes(np.full((3, 2), np.nan), np.zeros((3, 2)))


def test_layout_archive_rejects_replaced_positions_and_false_deduplication():
    """Equal configurations must use the same raw results before we report an effect."""
    from collider_ml.evaluation.layout_records import check_outputs

    before = np.array([[17, 32, 0], [22, 32, 7]])
    after = np.array([[17, 24, 1], [23, 32, 30]])
    outputs = np.zeros((2, 4, BATCH, 2), np.float32)
    outputs[0, 3] = 1.
    outputs[1, 2:] = 2.
    check_outputs(outputs, before, after, np.float32)
    for invalid in [outputs.copy().astype(float), outputs[:1], outputs[:, :, :-1]]:
        with pytest.raises(ValueError):
            check_outputs(invalid, before, after, np.float32)
    outputs[0, 1, 62, 1] = .3
    with pytest.raises(ValueError):
        check_outputs(outputs, before, after, np.float32)


def test_controlled_inference_reuses_equal_shapes_and_preserves_every_slot():
    """A diagnostic function sensitive to slot and padding must not be averaged over a batch."""
    from collider_ml.evaluation.layout_records import counterfactuals

    calls = []

    def classifier(*, fourmomenta, scalars, mask, is_spurion):
        calls.append(tuple(mask.shape))
        assert not torch.is_grad_enabled()
        return torch.stack([torch.arange(len(mask)), is_spurion.int().argmax(1)], dim=1).to(scalars.dtype)

    sample = JetSample(np.arange(16, dtype=np.float32).reshape(4, 4), np.ones((4, 6), 'f'), 1, 25)
    collate = JetCollator(include_spurions=True, auxiliary_scalars="none", pad_to_multiple_of=8)
    base = collate([sample])
    out = counterfactuals(classifier, base, [4, 32, 4], [9, 24, 3], "cpu", torch.float64)
    assert calls == [(BATCH, 32), (BATCH, 32), (BATCH, 24)]
    assert out.dtype == np.float64 and out.shape == (4, BATCH, 2)
    np.testing.assert_array_equal(out[:, 5], [[5, 4], [5, 4], [5, 9], [5, 9]])
    np.testing.assert_array_equal(out[0, :, 0], np.arange(BATCH))


def test_validation_sources_refer_to_the_same_canonical_inputs():
    from collider_ml.evaluation.layout_records import validation_logits
    from collider_ml.evaluation.qg_followup import PREFIX

    fit, labels, logits = validation_logits()
    assert logits["selection"].shape == (PREFIX, 2)
    assert len(labels) == len(logits["m4a"]) == len(logits["slim"])
    assert fit["inputs"]["val"] != fit["inputs"]["test"]


@pytest.mark.parametrize("done", [0, 1, 2])
def test_reporting_must_retain_archive_failures_and_compare_models(done):
    from collider_ml.publication.layout_report import compact, interpretation, manuscript

    observed = dict(maximum=1e-4, mean=2e-6, flips=3, changed=16, n=160)
    record = dict.fromkeys(("slot", "move", "extend", "shrink", "complete"), observed)
    model = {"fp32": dict(record, slot_range=.04), "fp64": dict(record, slot_range=.05),
             "archive": {"full": observed}}
    keys = ("m4a", "slim")[:done]
    data = {"n": 160, "full": observed, "models": dict.fromkeys(keys, model)}
    text = compact(data)
    if done < 2:
        assert "pending" in text.lower()
    if done:
        assert "mismatch" in interpretation(data).lower()
        assert "mismatch" in manuscript(data).lower()
    if done == 2:
        assert "M4a (ours)" in text and "L-GATr-slim (prior)" in text
        assert text.count("0.0001") >= 4
        assert "smaller" not in interpretation(data)
