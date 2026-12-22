"""Prevent checkpoint or training changes from being presented as evaluation-only interventions."""

import json
from pathlib import Path

import pytest

from collider_ml.pipeline import (
    check_frozen_selection,
    evaluation_source,
    load_yaml_config,
    run_experiment,
)

ROOT = Path(__file__).resolve().parents[1]


def test_reflections_reuse_unaugmented_selected_weights():
    """Only the evaluation transformation may change for the direct TTA comparison."""
    path = ROOT / "configs/t2_b1_top_omni_s_tta.yaml"
    cfg = load_yaml_config(path)
    base = load_yaml_config(ROOT / "configs/t2_b1_top_omni_s.yaml")
    assert evaluation_source(cfg) == base
    with pytest.raises(ValueError, match="evaluate.py"):
        run_experiment(path, eval_only=False)
    cfg["data"]["max_constituents"] //= 2
    with pytest.raises(ValueError, match="source"):
        evaluation_source(cfg)


def test_control_reuses_original_model_and_cannot_change_training_data():
    """C1b reorders only test inputs. Require M2v2 instead of relying on tensor shapes."""
    cfg = load_yaml_config(next((ROOT / "configs").glob("t1_c1b*.yaml")))
    source = evaluation_source(cfg)
    assert source["run_id"] == "t1_m2_c2_top_muon_s42"
    assert not source["data"].get("shuffle_test_features")
    cfg["model"]["pair_smooth_floors"] = True
    with pytest.raises(ValueError, match="source"):
        evaluation_source(cfg)


def test_latest_or_wrong_training_identity_is_rejected(monkeypatch):
    cfg = {"run_id": "expected", "dataset": "top"}
    selected = {"run_id": "expected", "global_step": 4, "best_step": 4, "recipe_sha256": "a"}
    monkeypatch.setattr("collider_ml.pipeline.training_identity", lambda *args: "a")
    check_frozen_selection(selected, cfg, {}, "digest")
    for patch in (
        {"run_id": "other"},
        {"best_step": 2},
        {"best_step": None},
        {"global_step": 0, "best_step": 0},
        {"recipe_sha256": "other"},
        {"recipe_sha256": None},
    ):
        with pytest.raises(ValueError):
            check_frozen_selection({**selected, **patch}, cfg, {}, "digest")


def test_legacy_selection_requires_the_audited_file_and_recipe():
    """Legacy runs cannot prove their training order. Check identity against the audited record."""
    source = load_yaml_config(ROOT / "configs/t1_m2_c2_top_muon.yaml")
    row = json.loads((ROOT / "results/_provenance.json").read_bytes())[source["run_id"]]
    state = {"run_id": source["run_id"], "global_step": row["best_step"]}
    check_frozen_selection(state, source, {}, row["best_checkpoint_sha256"])
    with pytest.raises(ValueError):
        check_frozen_selection(state, source, {}, "substitute")
    source["seed"] += 1
    with pytest.raises(ValueError):
        check_frozen_selection(state, source, {}, row["best_checkpoint_sha256"])
