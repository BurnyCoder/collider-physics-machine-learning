"""Adversarial tests for displaying the right measurements on the right trajectory."""

import json
from pathlib import Path

import pytest
import torch

from collider_ml.dashboard.server import get_run_state
from collider_ml.training.optimizers import compute_irrep_spectral_ratio


def test_do_not_mix_similar_run_names_or_lose_the_latest_validation(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LOGS_DIR", str(tmp_path))
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path))
    (tmp_path / "m_extra_20261222_112234.log").write_text("wrong run")
    events = [{"step": i, "loss_total": i / 10} for i in range(1, 8)]
    events.insert(4, {"step": 4, "val_roc_auc": 0.6})
    events.append({"step": 7, "val_roc_auc": 0.7})
    path = tmp_path / "m_metrics.jsonl"
    path.write_text("\n".join(map(json.dumps, events)) + '\n{"step":')
    view = get_run_state("m", max_points=5)
    assert view["log_tail"] == []
    assert len(view["records"]) <= 5
    assert view["records"][0] == events[0] and view["records"][-1] == events[-1]
    assert [r["step"] for r in view["records"] if "val_roc_auc" in r] == [4, 7]
    assert view["total_records"] == len(events)
    assert view["latest_train"]["step"] == 7
    assert view["latest_validation"] == events[-1]
    assert view["invalid_rows"] == 1
    (tmp_path / "m_20261222_101010.log").write_text("begin\nend\n")
    (tmp_path / "m.json").write_text('{"run_id":"unrelated"}')
    assert get_run_state("m", log_lines=1)["log_tail"] == ["end"]
    assert get_run_state("m")["final_result"] is None


def test_unavailable_gradient_ratio_is_not_one():
    """A dense baseline has no hidden vector/scalar matrix pairs."""
    model = torch.nn.Linear(3, 2)
    model(torch.ones(1, 3)).sum().backward()
    assert "irrep_spectral_ratio" not in compute_irrep_spectral_ratio(model)


@pytest.mark.parametrize("size", [2, 3, 4, 7, 11])
def test_decimation_exposes_last_measurements_even_if_chart_is_small(tmp_path, monkeypatch, size):
    monkeypatch.setenv("LOGS_DIR", str(tmp_path))
    events = [{"step": i, "val_roc_auc": 0.6} for i in range(1, 14)]
    events.append({"step": 14, "loss_total": 1.0})
    (tmp_path / "m_metrics.jsonl").write_text("\n".join(map(json.dumps, events)))
    view = get_run_state("m", max_points=size)
    assert len(view["records"]) <= size
    assert view["latest_validation"] == events[-2]
    assert view["latest_train"] == events[-1]
    assert view["records"][0] == events[0] and view["records"][-1] == events[-1]
