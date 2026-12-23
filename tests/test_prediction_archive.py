"""Fault injection after inference must leave the complete ordered predictions available."""

import logging

import numpy as np
import pytest


def test_failure_during_scoring_preserves_validation_and_test_predictions(tmp_path, monkeypatch):
    """Supply frozen fake scores and fail as soon as the independent score calculation starts."""
    import torch

    from collider_ml import pipeline as p
    from collider_ml.data.datasets import build_synthetic_top_dataset

    model = torch.nn.Linear(2, 2)
    checkpoint = tmp_path / "best.pt"
    torch.save({"model_state": model.state_dict(), "global_step": 1, "recipe_sha256": "abc"}, checkpoint)
    cfg = {"run_id": "archive", "data": {}, "training": {"device": "cpu"}, "evaluation": {"run_linear_probes": False}}
    data = {"num_classes": 2, "class_names": ["negative", "positive"]}
    for split, size in [("val", 8), ("test", 15)]:
        data[split+"_ds"] = build_synthetic_top_dataset(size, 3)
        data[split+"_loader"] = split
    seen = []

    def predict(*, loader, **kwargs):
        seen.append(loader)
        labels = data[loader+"_ds"].labels
        logits = np.column_stack((labels, 1-labels)).astype("f4")
        return {"logits": logits, "targets": labels, "indices": np.arange(len(labels))}

    def stop(*args, **kwargs):
        raise RuntimeError("interrupted during scoring")

    monkeypatch.setattr(p, "check_frozen_selection", lambda *args: None)
    monkeypatch.setattr(p, "evaluate_loader", predict)
    monkeypatch.setattr(p, "fit_temperature_scaling", lambda *args: 1.)
    monkeypatch.setattr(p, "compute_binary_metrics", stop)

    def evaluate():
        p.evaluate_and_diagnose_phase(model, checkpoint, data, cfg, logging.getLogger(), checkpoint_dir=tmp_path)

    with pytest.raises(RuntimeError, match="during scoring"):
        evaluate()
    assert seen == ["val", "test"]
    archive = tmp_path / "archive/predictions.npz"
    with np.load(archive, allow_pickle=False) as arrays:
        for split in seen:
            labels = data[split+"_ds"].labels
            np.testing.assert_array_equal(arrays[split+"_targets"], labels)
            np.testing.assert_array_equal(arrays[split+"_logits"][:, 0], labels)
            np.testing.assert_array_equal(arrays[split+"_indices"], np.arange(len(labels)))
            assert arrays[split+"_panel_sha256"].item() == p._panel_digest(data[split+"_ds"])
        assert arrays["run_id"].item() == cfg["run_id"]
        assert arrays["checkpoint_sha256"].item() == p.digest(checkpoint)
        assert arrays["val_temperature"].item() == 1.
    # A caller accidentally using the same output path for a different checkpoint
    # should fail before touching either panel again.
    original = archive.read_bytes()
    torch.save({"model_state": model.state_dict(), "global_step": 2}, checkpoint)
    with pytest.raises(FileExistsError):
        evaluate()
    assert seen == ["val", "test"]
    assert archive.read_bytes() == original
