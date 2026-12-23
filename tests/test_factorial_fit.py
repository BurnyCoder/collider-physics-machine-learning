"""Run small real model and loader checks without granting the code any test input."""

import json
import logging

import numpy as np
import pytest
import torch

from collider_ml.data.datasets import CSRJetDataset, build_synthetic_top_dataset
from collider_ml.evaluation.factorial import config
from collider_ml.pipeline import _panel_digest, build_model_phase, training_identity


def test_loader_respects_fixed_microbatches_and_withholds_assessment_split(monkeypatch, tmp_path):
    """Expose the exact row order before applying the validation-only length sort."""
    from collider_ml.training.factorial_fit import prepare

    train, val = [build_synthetic_top_dataset(
        n_jets=48, seed=seed, min_constituents=8, max_constituents=24
    ) for seed in (2, 4)]
    sources = {"train.csr.h5": train, "val.csr.h5": val}
    monkeypatch.setattr(CSRJetDataset, "from_csr_h5", lambda path, **kwargs: sources[path.name])
    cfg = config(1)
    cfg["training"].update(batch_size=4, eval_batch_size=4)
    order = np.random.default_rng(42).permutation(48).astype("u4")[:16]
    ids = np.array([3, 5, 6, 12, 14, 17, 26, 32])
    rows = {"panel": ids, "order": order[None, :]}
    meta = {"panels": {"train": _panel_digest(train), "val": _panel_digest(val)}}
    labels = {"train": train.labels.copy(), "val": val.labels.copy()}
    data, collate = prepare(cfg, tmp_path, (meta, rows, labels))
    assert "test_ds" not in data and "test_loader" not in data
    batches = data["train_loader"]
    for i, batch in enumerate(batches):
        assert "indices" not in batch
        np.testing.assert_array_equal(batch["labels"], train.labels[order[i*4:i*4+4]])
    np.testing.assert_array_equal(np.concatenate(batches.rows), order)
    checks = [(int(i), int(y)) for b in data["val_loader"] for i, y in zip(b["indices"], b["labels"], strict=True)]
    assert sorted(checks) == list(enumerate(val.labels[ids]))
    before = training_identity(cfg, data)
    assert training_identity({**cfg, "factorial": config(2)["factorial"]}, data) != before
    train.labels[0] = 1-train.labels[0]
    with pytest.raises(ValueError):
        prepare(cfg, tmp_path, (meta, rows, labels))


def test_same_seed_has_identical_start_but_different_capacity():
    """Probe after hooks are installed and confirm zero initialization and surviving gradients."""
    from collider_ml.release import release_inputs
    from collider_ml.training.control_fit import state_hash
    from collider_ml.training.factorial_fit import initial_logits, norms
    from collider_ml.training.trainer import forward_model_batch

    ds = build_synthetic_top_dataset(n_jets=8, seed=2, min_constituents=8, max_constituents=24)
    starts = []
    for cell in range(1, 5):
        cfg = config(cell)
        cfg["model"].update(num_blocks=2, hidden_v_channels=8, hidden_s_channels=24, num_heads=4)
        torch.manual_seed(cfg["seed"])
        spec, collate = release_inputs(cfg)
        model = build_model_phase(cfg, spec, {}, logging.getLogger())
        assert tuple(model.training_factors) == tuple(cfg["factorial"].values())
        batch = collate([ds[i] for i in range(len(ds))])
        rng = torch.get_rng_state()
        starts.append((state_hash(model), initial_logits(model, batch, torch.device("cpu"))))
        assert torch.equal(rng, torch.get_rng_state()) and model.training
        assert norms(model) == {"sv": 0., "vs": 0., "pair": 0.}
        # Test one optimizer step on synthetic data. Shared components must still learn.
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        torch.nn.functional.cross_entropy(forward_model_batch(model, batch), batch["labels"]).backward()
        optimizer.step()
        c, p = model.training_factors
        assert {k: int(v > 0) for k, v in norms(model).items()} == {"sv": c, "vs": c, "pair": p}
        assert state_hash(model) != starts[-1][0]
    assert all(w == starts[0][0] and np.array_equal(z, starts[0][1]) for w, z in starts[1:])


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_four_synthetic_fits_restore_saved_weights_and_contrasts(tmp_path, monkeypatch, device):
    """Compare CPU eager and captured CUDA paths to the same factorial requirements."""
    from collider_ml.evaluation import factorial_records as records
    from collider_ml.release import release_inputs
    from collider_ml.training import factorial_fit as training
    from collider_ml.training.control_fit import state_hash

    if device == "cpu":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    train, val = [build_synthetic_top_dataset(
        n_jets=24, seed=seed, min_constituents=8, max_constituents=16
    ) for seed in (2, 4)]
    val.labels[:] = np.arange(len(val)) % 2
    sources = {"train.csr.h5": train, "val.csr.h5": val}
    monkeypatch.setattr(CSRJetDataset, "from_csr_h5", lambda path, **kwargs: sources[path.name])
    order = np.random.default_rng(42).permutation(24).astype("u4")[:16]
    rows = {"panel": np.arange(12, 24), "order": order[None, :]}
    meta = {"arrays": {"inputs": "tiny"}, "panels": {"train": _panel_digest(train), "val": _panel_digest(val)}}
    locked = meta, rows, {"train": train.labels.copy(), "val": val.labels.copy()}

    def fixture(cell):
        cfg = config(cell)
        cfg["model"].update(num_blocks=2, hidden_v_channels=8, hidden_s_channels=24, num_heads=4)
        cfg["training"].update(
            batch_size=4, eval_batch_size=4, max_steps=2, grad_accum_steps=2, use_cuda_graphs=(device == "cuda"),
            device=device, val_interval_steps=2, max_val_batches=3,
        )
        return cfg

    env = {"DATA_DIR": tmp_path, "DEVICE": device, "CHECKPOINT_DIR": tmp_path/"weights", "LOGS_DIR": tmp_path/"logs"}
    for m in (training, records):
        monkeypatch.setattr(m, "UPDATES", 2)
        monkeypatch.setattr(m, "SIZE", 12)
        monkeypatch.setattr(m, "config", fixture)
        monkeypatch.setattr(m, "verified_inputs", lambda **kwargs: locked)
    monkeypatch.setattr(training, "code_version", lambda: "1"*40)
    if device == "cpu":
        monkeypatch.setattr(training, "required_device", lambda: torch.device("cpu"))
    out = tmp_path/"results"
    with pytest.raises(ValueError, match="skip"):
        training.fit(2, env, logging.getLogger(), out)
    for cell in range(1, 5):
        row = training.fit(cell, env, logging.getLogger(), out)
        cfg = fixture(cell)
        spec, _ = release_inputs(cfg)
        restored = build_model_phase(cfg, spec, {}, logging.getLogger())
        saved = env["CHECKPOINT_DIR"]/cfg["run_id"]/"model_weights.pt"
        restored.load_state_dict(torch.load(saved, weights_only=True), strict=True)
        assert state_hash(restored) == row["final_state"]
        assert row["checkpoint_saved"]
    # Keep one shared sub-panel outside the training path. Test all four raw
    # losses and verify that the primary test schedule stays untouched.
    keep = np.arange(12) < 10
    monkeypatch.setattr(records, "truth_subset", lambda _: (keep, {"kept": [5, 5]}))
    result = records.verify(out)
    # Repeat from serialized files as served to a reader, with only validation accessible.
    del sources["train.csr.h5"]
    check_released_predictions(result["cells"], locked, env, out, torch.device(device))
    a = result["analysis"]
    for k, item in result["sensitivity"]["contrasts"].items():
        assert item["full"] == a["contrasts"][k]["values"]
    assert len(result["sensitivity"]["cells"]) == 4
    # Check the alternative implementation directly from the four saved logit files.
    from scripts import verify_factorial_scores as reference

    monkeypatch.setattr(reference, "EARLY", out)
    monkeypatch.setattr(reference, "ROOT", tmp_path)
    (tmp_path/"controls").mkdir()
    np.savez(tmp_path/"controls"/"inputs.npz", val=val.labels)
    np.savez(out/"inputs.npz", panel=rows["panel"])
    np.savez(out/"truth.npz", keep=keep)
    (out/"analysis.json").write_text(json.dumps(a))
    (out/"truth_sensitivity.json").write_text(json.dumps(result["sensitivity"]))
    reference.verify()
    monkeypatch.setattr(records, "truth_subset", lambda _: (keep, {"kept": [1, 9]}))
    limited = records.verify(out)
    assert limited["analysis"] == a
    assert not limited["sensitivity"]["cells"] and not limited["sensitivity"]["contrasts"]
    assert a["complete_blocks"] == 1 and a["tests"] is None
    with pytest.raises(ValueError):
        training.fit(4, env, logging.getLogger(), out)


def check_released_predictions(cells, locked, env, directory, device):
    """Reconstruct every arm and require the verifier to reject a swapped mask and false AUC."""
    from collider_ml.evaluation.factorial_replay import verified_replay
    from scripts.replay_factorial import replay

    root = env["CHECKPOINT_DIR"]
    for cell in cells:
        folder = root/cell["config"]["run_id"]
        (folder/"fit.json").write_text(json.dumps(cell))
        for key in ("config", "samples"):
            (folder/("examples.json" if key == "samples" else "config.json")).write_text(json.dumps(cell[key]))

    def run():
        replay(cells, locked, root.joinpath, "b"*40, env["DATA_DIR"], directory, device, directory)

    run()
    receipt = verified_replay(cells, directory)
    assert len(receipt["runs"]) == len(cells)
    assert all(r["same_rows"] == r["n"] for r in receipt["runs"].values())
    with pytest.raises(ValueError):
        verified_replay(cells[:-1], directory)
    path = directory/"replay.json"
    next(iter(receipt["runs"].values()))["replayed_auc"] += .25
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="AUC"):
        verified_replay(cells, directory)
    path.unlink()
    (root/cells[0]["config"]["run_id"]/"config.json").write_text(json.dumps(cells[1]["config"]))
    with pytest.raises(ValueError, match="config"):
        run()
