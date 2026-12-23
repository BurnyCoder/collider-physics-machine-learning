"""Tiny integration check of the actual QG fit, checkpoint selection and row replay."""

import json
import logging

import numpy as np
import pytest
import torch

from collider_ml.data.datasets import CSRJetDataset, build_synthetic_top_dataset
from collider_ml.evaluation import qg_order, qg_records
from collider_ml.evaluation.evidence import digest
from collider_ml.evaluation.qg_followup import RUN, configuration
from collider_ml.pipeline import _panel_digest
from collider_ml.training import qg_fit, trainer
from collider_ml.training.control_fit import tensor_hash


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_qg_only_consumes_train_and_validation_and_restarts(tmp_path, monkeypatch, device):
    """Interrupt a fresh fit halfway through an epoch and verify the full public trace."""
    cfg = configuration()
    cfg["model"].update(num_blocks=2, hidden_v_channels=8, hidden_s_channels=24, num_heads=4)
    cfg["training"].update(
        device=device, batch_size=4, grad_accum_steps=2, eval_batch_size=4,
        warmup_steps=2, max_steps=8, max_val_batches=4, val_interval_steps=2,
        log_interval_steps=2, use_cuda_graphs=(device == "cuda"),
    )
    cfg["data"].update(prefetch_batches=2)
    if device == "cpu":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(qg_fit, "device_name", lambda: "CPU fixture")
    monkeypatch.setattr(qg_fit, "code_version", lambda: "1"*40)
    datasets, inputs = {}, {}
    for i, split in enumerate(("train", "val")):
        x = build_synthetic_top_dataset(32, seed=i, min_constituents=8, max_constituents=16)
        x.labels[:] = np.arange(32) % 2
        features = np.random.default_rng(i).normal(size=(len(x.p4_flat), 6)).astype("f4")
        ds = CSRJetDataset(x.offsets, x.p4_flat, x.labels, features, max_constituents=128)
        inputs[split] = _panel_digest(ds)
        datasets[split+".csr.h5"] = ds
    monkeypatch.setattr(CSRJetDataset, "from_csr_h5", lambda path, **kw: datasets[path.name])
    for m in (qg_fit, qg_records):
        monkeypatch.setattr(m, "PREFIX", 16)
        monkeypatch.setattr(m, "STEPS", (2, 4, 6, 8))
        monkeypatch.setattr(m, "configuration", lambda: cfg)
        monkeypatch.setattr(m, "input_record", lambda: inputs)
    monkeypatch.setattr(qg_order, "DIRECTORY", tmp_path)
    monkeypatch.setattr(qg_records, "RESULTS", tmp_path)
    train = datasets["train.csr.h5"]
    columns = qg_order.columns(train.labels, train.jet_lengths())
    (tmp_path/"training_columns.json").write_text(json.dumps(columns))
    source = tmp_path/"frozen/qg_exp.npz"
    source.parent.mkdir()
    np.savez(source, val_y=datasets["val.csr.h5"].labels)
    audit = {"panel_sha256": digest(source), "splits": {"train": {"class_counts": [16, 16]}}}
    (tmp_path/"_split_audit.json").write_text(json.dumps({"qg_exp": audit}))

    def fit(home):
        env = {"DEVICE": device, "DATA_DIR": home, "CHECKPOINT_DIR": home/"weights", "LOGS_DIR": home/"logs"}
        record = qg_fit.fit(env, logging.getLogger(), home/"out")
        saved = torch.load(home/"weights"/RUN/"model_weights.pt", weights_only=True)
        assert record["selected_state"] == tensor_hash(saved)
        return qg_records.verify_fit(home/"out", replay_sampler=True)

    original = fit(tmp_path/"full")
    original_save = trainer._save_checkpoint_atomic

    def stop_after_latest(path, data):
        original_save(path, data)
        if path.name == "latest.pt" and data["global_step"] == 2:
            raise InterruptedError("simulated failure")

    partial = tmp_path/"interrupted"
    monkeypatch.setattr(trainer, "_save_checkpoint_atomic", stop_after_latest)
    with pytest.raises(InterruptedError):
        fit(partial)
    monkeypatch.setattr(trainer, "_save_checkpoint_atomic", original_save)
    recovered = fit(partial)
    assert recovered["restarts"] == [2]
    for key in ("best_step", "selected_state", "states", "trajectory_sha256", "validation_aucs"):
        assert recovered[key] == original[key]
    with pytest.raises(ValueError):
        fit(partial)
    # A correct selection step is insufficient if the record gives a different
    # learning rate or an invented validation metric. Try independent alterations.
    path = partial / "out/fit.json"
    archived = path.read_bytes()
    accepted = []
    for field in ("lr", "epoch", "loss_ce", "val_loss", "val_ece_raw", "primary_val_score"):
        altered = json.loads(archived)
        if field == "primary_val_score":
            altered["best_metrics"][field] = 0.
        else:
            row = next(r for r in altered["history"] if field in r)
            row[field] = float("nan") if field.startswith("val_") else row[field] + 1
        path.write_text(json.dumps(altered))
        try:
            qg_records.verify_fit(partial/"out")
        except ValueError:
            pass
        else:
            accepted.append(field)
    path.write_bytes(archived)
    assert not accepted
