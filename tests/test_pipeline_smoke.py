"""Train, extend a synthetic run, evaluate and inspect the dashboard. See test_resume_order.py for crash recovery."""

from __future__ import annotations

from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from collider_ml.dashboard.server import app
from collider_ml.pipeline import run_experiment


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
            "max_steps": 2,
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

    cfg_path_1 = tmp_path / "smoke_part1.yaml"
    cfg_path_1.write_text(yaml.safe_dump(cfg_base), encoding="utf-8")

    # Part 1: train steps 0 -> 2
    res1 = run_experiment(cfg_path_1, eval_only=False, resume=True)
    assert (ckpt_dir / "pytest_smoke_t1" / "latest.pt").exists()
    assert (ckpt_dir / "pytest_smoke_t1" / "best.pt").exists()
    assert (res_dir / "pytest_smoke_t1.json").exists()
    assert res1["overlap_audit"] == 0
    assert "jet_mass" in res1["linear_probes"]
    assert "qcd_dcorr" in res1["mass_sculpting"]
    assert len(res1["samples"]) > 0

    # Part 2: simulate restart and resume from step 2 -> step 4
    cfg_base["training"]["max_steps"] = 4
    cfg_path_2 = tmp_path / "smoke_part2.yaml"
    cfg_path_2.write_text(yaml.safe_dump(cfg_base), encoding="utf-8")
    res2 = run_experiment(cfg_path_2, eval_only=False, resume=True)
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
