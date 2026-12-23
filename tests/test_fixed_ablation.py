"""Independent counterexamples and exact controls for the fixed-weight interventions."""

import itertools
from math import sqrt

import numpy as np
import pytest
import torch

from collider_ml.evaluation.ablation import (
    DIRECTIONS,
    FACTORS,
    NEGATIVE,
    UNMODIFIED,
    compare_states,
    paired_loss,
)


def test_matrix_covers_binary_and_half_interventions_without_selection():
    """Every combination appears once, including the native configuration."""
    assert len(DIRECTIONS) == 3 and len(NEGATIVE) == 2
    assert len(FACTORS) == len(set(FACTORS.values())) == 11
    expected = set(itertools.product((0, 1), repeat=3)) | set(itertools.permutations((1, 1, .5)))
    assert set(FACTORS.values()) == expected
    assert FACTORS[UNMODIFIED] == (1, 1, 1)


def test_paired_standard_error_keeps_class_weights_and_covariance():
    """A fixed class offset contributes no within-class sampling variance."""
    labels = np.array([0, 0, 0, 0, 1, 1])
    changes = np.array([1., 5., 4., 7., 35., 30.])
    result = paired_loss(changes, labels)
    assert result["estimate"] == pytest.approx(sum(changes) / len(changes))
    expected = sqrt((4*np.var(changes[:4], ddof=1) + 2*np.var(changes[4:], ddof=1))/36)
    assert result["se"] == pytest.approx(expected)
    assert paired_loss(changes + labels * 7, labels)["se"] == pytest.approx(expected)
    assert paired_loss(1.0 * labels, labels)["se"] == 0
    for bad in (labels[:5], labels.astype(float) + .1, labels * 2):
        with pytest.raises(ValueError):
            paired_loss(changes[:len(bad)], bad)


def test_score_sign_decisions_ties_and_loss_interactions():
    """Change one row in each direction and keep the last row excluded."""
    labels = np.array([0, 1, 1, 0, 1, 1, 0])
    reference = np.zeros((len(labels), 2), np.float32)
    keep = np.arange(len(labels)) < 6
    logits = {name: reference.copy() for name in (*FACTORS, *NEGATIVE)}
    # Removing both paths has a unique large interaction in this artificial network.
    logits["pair+sv"][:, 1] = [-10, -5, 0, 0, 0, 0, -30]
    logits["pair+sv+vs"][:, 1] = [-10, -5, 0, 0, 0, 0, -30]
    logits["vs"][:, 1] = [0, -200, 0, 0, 0, 0, 200]
    out = compare_states(logits, labels, keep)
    assert out["states"][UNMODIFIED]["roc_auc"] == .5
    assert out["states"][UNMODIFIED]["accuracy"] == pytest.approx(4/6)
    row = out["states"]["pair+sv"]
    assert row["improved"] == row["harmed"] == 1
    assert [row["row"] for row in out["examples"].values()] == [0, 1]
    assert out["examples"]["1"]["probabilities"]["vs"] == pytest.approx(np.exp(-200), abs=1e-95)
    assert row["same_rows"] == 4 and row["changed_decisions"] == 2
    true = np.logaddexp(0., [-10., 5., 0., 0., 0., 0.]).mean() - np.log(2)
    assert row["difference"]["estimate"] == pytest.approx(true)
    assert out["interactions"]["pair+sv"]["estimate"] == pytest.approx(true)
    assert out["states"]["vs"]["nll"] == pytest.approx((200+5*np.log(2))/6)
    # Only the single vs term remains in the third difference for these values.
    assert out["interactions"]["pair+sv+vs"]["estimate"] == pytest.approx((200-np.log(2))/6)
    for k in logits:
        if k not in NEGATIVE and k != UNMODIFIED:
            logits[k][-1] += 4
    assert compare_states(logits, labels, keep) == out
    # The structural controls are checked even on excluded validation rows.
    logits[NEGATIVE[0]][-1, 1] = 2.
    with pytest.raises(ValueError):
        compare_states(logits, labels, keep)
    del logits[NEGATIVE[0]]
    with pytest.raises(ValueError):
        compare_states(logits, labels, keep)

def tiny_network():
    """Give the added paths nonzero parameters so removing a live path is detectable."""
    from collider_ml.data.datasets import JetCollator, build_synthetic_top_dataset
    from collider_ml.models.coupled_slim import ExtendedLGATrSlim

    torch.manual_seed(101)
    ds = build_synthetic_top_dataset(n_jets=8, seed=3, min_constituents=8, max_constituents=16)
    batch = JetCollator(include_spurions=True)([ds[i] for i in range(8)])
    model = ExtendedLGATrSlim(
        in_s_channels=batch["scalars"].shape[-1], out_channels=2, num_blocks=3,
        hidden_v_channels=8, hidden_s_channels=24, num_heads=4, mlp_ratio=2,
        use_class_attn=False, use_per_grade_norm=False,
        use_coupled_glu=True, use_pair_bias=True, pair_smooth_floors=True,
    ).eval()
    with torch.no_grad():
        model.pair_encoder.fc_out.weight.normal_(std=.1)
        for block in model.blocks:
            block.mlp.s_to_v_gate.weight.normal_(std=.1)
            block.mlp.v_to_s_out.weight.normal_(std=.1)
    return model, batch


def test_mask_is_address_stable_and_restores_after_failure():
    """Compare the real parameter edit to explicit zero outputs without changing the model mode."""
    from collider_ml.evaluation.ablation import intervention
    from collider_ml.training.trainer import forward_model_batch

    model, batch = tiny_network()
    original = {k: (v.clone(), v.data_ptr()) for k, v in model.named_parameters()}
    before = forward_model_batch(model, batch)
    before.sum().backward()
    assert model.blocks[-1].attention.bias_gate.grad.abs().max().item() == 0
    assert model.blocks[0].attention.bias_gate.grad.abs().max().item() > 0
    for name in NEGATIVE:
        with intervention(model, name):
            assert any(not torch.equal(p, original[k][0]) for k, p in model.named_parameters())
            assert torch.equal(forward_model_batch(model, batch), before)
    with pytest.raises(RuntimeError, match="deliberate"):
        with intervention(model, "pair+sv"):
            assert all(p.data_ptr() == original[k][1] for k, p in model.named_parameters())
            raise RuntimeError("deliberate")
    for k, p in model.named_parameters():
        torch.testing.assert_close(p, original[k][0], atol=0, rtol=0)
    for name in FACTORS:
        with intervention(model, name):
            result = forward_model_batch(model, batch)
        if name == UNMODIFIED:
            assert torch.equal(result, before)
            continue
        assert not torch.equal(result, before)
        # Forward hooks scale the computed contribution instead of its parameters.
        pair, sv, vs = FACTORS[name]
        def scale(amount):
            return lambda _module, _args, output: output * amount
        handles = [model.pair_encoder.register_forward_hook(scale(pair))]
        for block in model.blocks:
            handles.append(block.mlp.s_to_v_gate.register_forward_hook(scale(sv)))
            handles.append(block.mlp.v_to_s_out.register_forward_hook(scale(vs)))
        check = forward_model_batch(model, batch)
        for handle in handles:
            handle.remove()
        torch.testing.assert_close(result, check, atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError):
        with intervention(model, "unknown"):
            pass

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA replay requires the accelerator")
def test_capture_observes_each_parameter_edit_and_restoration():
    """Graph replay must read the live contribution after capture, including after a half edit."""
    from collider_ml.evaluation.ablation import CONDITIONS, intervention
    from collider_ml.training.cuda_graphs import BucketedCUDAGraphEvalRunner
    from collider_ml.training.trainer import forward_model_batch

    model, batch = tiny_network()
    device = torch.device("cuda")
    model.to(device)
    feature = {k: v.to(device) for k, v in batch.items() if k not in ("labels", "indices")}
    bs, length, channels = feature["scalars"].shape
    # Match the exact input length so the eager reference does not change SDPA shape.
    graph = BucketedCUDAGraphEvalRunner(model, bs, channels, device, buckets=(length,))
    reference = graph.forward(feature)
    assert reference is not None
    for name in CONDITIONS:
        with intervention(model, name):
            predicted = graph.forward(feature)
            eager = forward_model_batch(model, feature)
            torch.testing.assert_close(predicted, eager, rtol=2e-6, atol=2e-6)
            assert torch.equal(reference, predicted) == (name == UNMODIFIED or name in NEGATIVE)
        torch.testing.assert_close(graph.forward(feature), reference, rtol=0, atol=0)
    graph.clear()

def test_cache_requires_matching_source_parameters_and_state(tmp_path):
    """Reuse a completed validation pass only when its input, edit and bytes agree."""
    from collider_ml.evaluation.ablation_records import cached_state, store_state

    x = np.arange(12, dtype=np.float32).reshape(6, 2)
    row = {"step": "pair", "start": "a", "edit": "b"}
    assert cached_state(tmp_path, row) is None
    store_state(tmp_path, row, x, {"seconds": 1})
    actual, stats = cached_state(tmp_path, row)
    np.testing.assert_array_equal(actual, x)
    assert stats["seconds"] == 1
    for field in ("start", "edit"):
        with pytest.raises(ValueError):
            cached_state(tmp_path, {**row, field: "another"})
    with pytest.raises(ValueError):
        store_state(tmp_path, row, x+1, {"seconds": 1})
    (tmp_path / "pair.npz").write_bytes(b"partial")
    with pytest.raises(ValueError):
        cached_state(tmp_path, row)


def test_tampering_with_control_logits_or_contrast_is_detected(tmp_path, monkeypatch):
    """A valid archive digest alone cannot establish that the estimates match the array."""
    import json

    from collider_ml.evaluation import ablation_records as ar
    from collider_ml.evaluation.ablation import CONDITIONS
    from collider_ml.evaluation.control_records import save_arrays
    from collider_ml.evaluation.evidence import digest

    y = np.array([0, 0, 1, 1])
    raw = np.arange(8, dtype=np.float32).reshape(4, 2)
    mask = np.ones(4, dtype=bool)
    arrays = {k: raw.copy() for k in CONDITIONS}
    source = {"n_raw": len(y)}
    monkeypatch.setattr(ar, "reference", lambda _: (source, raw, y, mask))

    def publish(bad=False):
        target = tmp_path / "mock.npz"
        steps = {k: {"logits_sha256": ar.logit_hash(v), "seconds": 1} for k, v in arrays.items()}
        scores = compare_states(arrays, y, mask)
        if bad:
            scores["states"]["sv"]["difference"]["estimate"] = -1.
        save_arrays(target, **arrays)
        record = {"source": source, "steps": steps, "scores": scores, "predictions_sha256": digest(target)}
        (tmp_path / "mock.json").write_text(json.dumps(record))

    publish()
    ar.verify("mock", tmp_path)
    publish(bad=True)
    with pytest.raises((ValueError, AssertionError)):
        ar.verify("mock", tmp_path)
    # Even changing all identity checks consistently must disagree with the original release.
    for a in arrays.values():
        a[0, 0] += 1
    (tmp_path / "mock.npz").unlink()
    publish()
    with pytest.raises(ValueError):
        ar.verify("mock", tmp_path)

@pytest.mark.parametrize("arm,edit", [("11","intact"), ("00","pair+sv+vs"), ("10","pair"), ("01","sv+vs")])
def test_training_mask_preserves_layout_and_blocks_only_prescribed_gradients(arm, edit):
    """Match explicit omission, then check data gradients using nonzero parameters."""
    from collider_ml.evaluation.ablation import intervention
    from collider_ml.models.coupled_slim import apply_training_factors
    from collider_ml.training.trainer import forward_model_batch

    model, batch = tiny_network()
    before = {name: p.data_ptr() for name, p in model.named_parameters()}
    with intervention(model, edit):
        expected = forward_model_batch(model, batch)
    c, p = map(int, arm)
    apply_training_factors(model, coupling=c, pair=p)
    assert before == {name: param.data_ptr() for name, param in model.named_parameters()}
    actual = forward_model_batch(model, batch)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    model.train()
    forward_model_batch(model, batch).square().sum().backward()
    first = model.blocks[0]
    for layer, enabled in (
        (first.attention.bias_gate, p),
        (model.pair_encoder.fc_out.weight, p),
        (first.mlp.s_to_v_gate.weight, c),
        (first.mlp.v_to_s_out.weight, c),
        (first.mlp.linear_up.linear_s.weight, 1),
    ):
        assert torch.isfinite(layer.grad).all()
        assert bool(layer.grad.abs().max().item()) == bool(enabled)
    with pytest.raises(ValueError):
        apply_training_factors(model, coupling=1, pair=1)
