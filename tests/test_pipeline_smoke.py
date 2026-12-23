"""Exercise a real interruption, one evaluation and the monitoring dashboard."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml
from fastapi.testclient import TestClient

from collider_ml import pipeline
from collider_ml.dashboard.server import app
from collider_ml.pipeline import run_experiment
from collider_ml.training import trainer


def test_end_to_end_train_resume_eval_and_dashboard(tmp_path: Path, monkeypatch) -> None:
    """Verify full lifecycle: 2-step train, resume to step 4, eval/diagnostics, and FastAPI endpoints."""
    ckpt_dir = tmp_path / "ckpts"
    res_dir = tmp_path / "results"
    log_dir = tmp_path / "logs"

    monkeypatch.setenv("CHECKPOINT_DIR", str(ckpt_dir))
    monkeypatch.setenv("RESULTS_DIR", str(res_dir))
    monkeypatch.setenv("LOGS_DIR", str(log_dir))

    cfg_base = {
        "run_id": "pytest_smoke_t1",
        "display_name": "Pytest Smoke Track 1",
        "track": "track1",
        "category": "main",
        "dataset": "synthetic_top",
        "seed": 42,
        "checkpoint_dir": str(ckpt_dir),
        "data": {
            "max_train_jets": 64,
            "max_val_jets": 32,
            "max_test_jets": 32,
            "max_constituents": 20,
            "include_spurions": True,
            "auxiliary_scalars": "none",
            "num_workers": 0,
        },
        "model": {
            "type": "extended_lgatr_slim",
            "num_blocks": 1,
            "hidden_v_channels": 8,
            "hidden_s_channels": 16,
            "num_heads": 4,
            "mlp_ratio": 2,
            "use_per_grade_norm": True,
            "use_coupled_glu": True,
            "use_pair_bias": True,
            "use_class_attn": True,
            "num_cls_blocks": 1,
            "num_cls_tokens": 2,
        },
        "optimizer": {"name": "muon", "lr": 1e-3, "weight_decay": 0.01},
        "loss": {"pauc_weight": 0.2},
        "training": {
            "batch_size": 16,
            "eval_batch_size": 16,
            "grad_accum_steps": 1,
            "max_steps": 4,
            "warmup_steps": 1,
            "val_interval_steps": 1,
            "log_interval_steps": 1,
            "use_amp": False,
            "device": "cpu",
        },
        "evaluation": {
            "bootstrap_samples": 20,
            "run_linear_probes": True,
            "max_probe_jets": 32,
            "run_mass_audit": True,
            "run_boost_sweep": True,
            "save_predictions": True,
        },
    }

    cfg_path = tmp_path / "smoke.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_base), encoding="utf-8")
    latest = ckpt_dir / "pytest_smoke_t1" / "latest.pt"
    res_path = res_dir / "pytest_smoke_t1.json"
    predictions = latest.with_name("predictions.npz")
    save = trainer._save_checkpoint_atomic

    def interrupt_after_save(path, data):
        """Stop after a durable save and before any assessment on test jets."""
        save(path, data)
        if path == latest and data["global_step"] == 2:
            raise InterruptedError("simulated interruption")

    with monkeypatch.context() as context:
        context.setattr(trainer, "_save_checkpoint_atomic", interrupt_after_save)
        with pytest.raises(InterruptedError, match="simulated interruption"):
            run_experiment(cfg_path, eval_only=False, resume=True)
    assert torch.load(latest, map_location="cpu", weights_only=False)["global_step"] == 2
    assert latest.with_name("best.pt").exists()
    assert not res_path.exists() and not predictions.exists()

    # Keep the original horizon and schedule when resuming the interrupted run.
    res2 = run_experiment(cfg_path, eval_only=False, resume=True)
    assert torch.load(latest, map_location="cpu", weights_only=False)["global_step"] == 4
    assert res_path.exists() and predictions.exists()
    assert res2["overlap_audit"] == 0
    assert "jet_mass" in res2["linear_probes"]
    assert "qcd_dcorr" in res2["mass_sculpting"]
    assert len(res2["samples"]) > 0
    assert res2["test_metrics"]["roc_auc"] >= 0.0

    # Part 3: verify FastAPI monitoring dashboard reads the live logs, samples, and results cleanly
    client = TestClient(app)
    r_list = client.get("/api/runs")
    assert r_list.status_code == 200
    assert any(r["run_id"] == "pytest_smoke_t1" for r in r_list.json()["runs"])

    r_run = client.get("/api/runs/pytest_smoke_t1")
    assert r_run.status_code == 200
    payload = r_run.json()
    assert len(payload["records"]) >= 4
    assert len(payload["samples"]) > 0
    assert len(payload["log_tail"]) > 0
    assert payload["final_result"] is not None

    # The archive can survive a crash between predictions and final reporting.
    # Even in that state we must refuse to touch the original training run.
    monkeypatch.setattr(pipeline, "prepare_data_phase", lambda *a, **k: pytest.fail("read data on retry"))
    with pytest.raises(FileExistsError):
        run_experiment(cfg_path, eval_only=False, resume=True)
    res_path.rename(res_path.with_suffix(".completed"))
    with pytest.raises(FileExistsError):
        run_experiment(cfg_path, eval_only=True)
