"""Exercise training and later assessment using a directory with no test data."""

import json
import logging
from copy import deepcopy
from functools import partial

import h5py
import numpy as np
import pytest
import torch

from collider_ml.data.datasets import CSRJetDataset, build_synthetic_top_dataset
from collider_ml.evaluation import control_records as records
from collider_ml.evaluation import controls
from collider_ml.pipeline import _panel_digest
from collider_ml.training import control_fit as run


def test_settings_are_the_original_without_test_or_undisclosed_parameter_changes():
    cfg = run.load_yaml_config(run.RECIPE)
    cfg.pop("evaluation")
    for cell, (seed, perm) in enumerate(controls.CELLS, 1):
        cfg["run_id"] = controls.identity(cell)
        cfg["seed"] = seed
        cfg["data"]["control_seed"] = perm
        assert run.configuration(cell) == cfg


class Tiny(torch.nn.Module):
    """Fail on any unexpected field, including row numbers or targets."""

    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(4, 2)

    def forward(self, *, fourmomenta, scalars, mask, is_spurion, return_features=False):
        return self.head(fourmomenta.sum(1) / 600)


def test_control_pipeline_keeps_all_states_and_rejects_relabelled_selection(tmp_path, monkeypatch):
    folder = tmp_path / "top/csr"
    folder.mkdir(parents=True)
    env = {
        "DATA_DIR": tmp_path,
        "CHECKPOINT_DIR": tmp_path / "models",
        "LOGS_DIR": tmp_path / "logs",
    }
    steps, size = (0, 1, 2), 16
    meta, raw = {"panel": {}, "inputs_sha256": "fixture"}, {}
    for split, seed in (("train", 1), ("val", 2)):
        ds = build_synthetic_top_dataset(n_jets=64, seed=seed)
        path = folder / f"{split}.csr.h5"
        with h5py.File(path, "w") as f:
            f["p4"], f["offsets"], f["labels"] = ds.p4_flat, ds.offsets, ds.labels
        raw[split] = ds.labels.astype("u1")
        meta["panel"][split] = _panel_digest(CSRJetDataset.from_csr_h5(path))
    meta["panel"]["selection"] = _panel_digest(CSRJetDataset.from_csr_h5(path, max_jets=size))
    raw["val_keep"] = np.ones(64, dtype=bool)
    raw["val_keep"][[3, 17, 22]] = False
    raw["assessment"] = controls.assessment_indices(raw["val_keep"], size)
    for module in (controls, records, run):
        monkeypatch.setattr(module, "SIZE", size)
        monkeypatch.setattr(module, "STEPS", steps)
        monkeypatch.setattr(module, "summarize", partial(controls.summarize, repeats=20))
    for module in (records, run):
        monkeypatch.setattr(module, "inputs", lambda: (meta, raw))
    cfg = run.load_yaml_config(run.RECIPE)
    cfg["optimizer"] = {"name": "adamw", "lr": 1.0e-4}
    cfg["training"].update(
        max_steps=2,
        val_interval_steps=1,
        batch_size=4,
        grad_accum_steps=2,
        device="cpu",
        max_val_batches=2,
        eval_batch_size=8,
        use_cuda_graphs=False,
        warmup_steps=1,
    )
    monkeypatch.setattr(run, "load_yaml_config", lambda _: deepcopy(cfg))
    monkeypatch.setattr(run, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(run, "build_model_phase", lambda *args: Tiny())
    out, logger = tmp_path / "study", logging.getLogger("test-controls")
    run.fit(1, env, out, logger)
    first = records.check_record(1, out)
    assert "assessment" not in first
    with pytest.raises(FileExistsError):
        run.fit(1, env, out, logger)
    run.assess(1, env, out, logger)
    complete = records.check_record(1, out, resample=True)
    assert complete["weights_sha256"] == first["weights_sha256"]
    assert complete["selection"] == first["selection"]
    assert complete["assessment_examples"]["1"][1]["index"] == 18
    with pytest.raises(FileExistsError):
        run.assess(1, env, out, logger)
    # Reopen this tiny local release using the complete verification path without Hub access.
    monkeypatch.syspath_prepend(str(run.ROOT))
    from scripts import audit_controls as audit

    monkeypatch.setattr(audit, "SIZE", size)
    monkeypatch.setattr(audit, "STEPS", steps)
    monkeypatch.setattr(audit, "DIRECTORY", out)
    monkeypatch.setattr(audit, "inputs", lambda: (meta, raw))
    monkeypatch.setattr(audit, "build_model_phase", lambda *args: Tiny())
    training, panels = audit.sealed_inputs(folder, 128)
    model_root = env["CHECKPOINT_DIR"]
    metadata = model_root / complete["run_id"] / "record.json"
    metadata.write_text(json.dumps(complete))
    deltas = {}
    result = audit.verify_cell(
        complete, model_root.joinpath, training, panels, torch.device("cpu"), logger, deltas
    )
    from collider_ml.publication.control_check import validate_cell

    # The receipt must reconstruct all comparisons, including a zero-change case.
    validate_cell(complete, result, deltas.copy(), raw["train"], out, steps)
    assert len(deltas) == len(panels) * len(steps) * 2
    changed = deepcopy(result)
    changed["first"]["assigned"]["loss_error"] += 1
    with pytest.raises(ValueError, match="first step"):
        validate_cell(complete, changed, deltas.copy(), raw["train"], out, steps)
    changed = deepcopy(result)
    changed["panels"]["assessment"]["0"]["replay_sha256"] = "missing"
    with pytest.raises(ValueError, match="replay"):
        validate_cell(complete, changed, deltas.copy(), raw["train"], out, steps)
    assert result["first"]["assigned"]["matches"]
    assert result["first"]["status"] == "assigned only"
    assert result["max_mass_error_gev"] < 1e-8
    for states in result["panels"].values():
        assert set(states) == set(map(str, steps))
        assert all(m["same_rows"] == size for m in states.values())
    (metadata.parent / "step-0.pt").write_bytes(b"wrong file")
    with pytest.raises(ValueError, match="digest mismatch"):
        audit.verify_cell(
            complete, model_root.joinpath, training, panels, torch.device("cpu"), logger, {}
        )
    # A bad denominator can change the reference score without changing the saved logits.
    changed = deepcopy(complete)
    changed["assessment_positive"] += 1
    (out / f"{controls.identity(1)}.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="assessment"):
        records.check_record(1, out)
    complete["selection"]["selected"] = 3 - complete["selection"]["selected"]
    (out / f"{controls.identity(1)}.json").write_text(json.dumps(complete))
    with pytest.raises(AssertionError):
        records.check_record(1, out)
