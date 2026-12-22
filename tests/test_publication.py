"""Prevent the most consequential reporting errors from recurring."""

import json
from pathlib import Path

import pytest

from collider_ml.publication.data import ROOT, block, load_study, update


def test_sources_and_permutation():
    data = load_study()
    main = data["runs"]["M2v3"]
    perm = data["runs"]["C1b"]
    assert main["dataset"] == "top" and main["seed"] == 42
    assert perm["mass"]["qcd_dcorr"] > 0.8
    assert perm["train_excluded"]["roc_auc"] == pytest.approx(0.49866022)
    assert perm["weights"] is None
    assert main["full"]["roc_auc"] - data["runs"]["B2"]["full"]["roc_auc"] == pytest.approx(
        data["pairs"]["B2"]["full"]["roc_auc"]["estimate"]
    )
    assert data["pairs"]["B2"]["full"]["r50"]["ci95_low"] <= 0
    assert len(data["references"]) >= 16


def test_missing_or_repeated_delimiters_fail_closed(tmp_path: Path):
    path = tmp_path / "paper.md"
    path.write_text("before\n" + block("scores", "old") + "\nafter", encoding="utf-8")
    update(path, {"scores": "new"})
    assert path.read_text(encoding="utf-8") == "before\n" + block("scores", "new") + "\nafter\n"
    with pytest.raises(ValueError):
        update(path, {"invisible": "oops"})
    path.write_text(path.read_text(encoding="utf-8") * 2, encoding="utf-8")
    with pytest.raises(ValueError):
        update(path, {"scores": "duplicated"})


def test_same_numbers_reach_readers():
    data = load_study()
    rendered = json.loads((ROOT / "site/data.json").read_bytes())
    assert rendered == data
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for path in (ROOT / "assets/figures").glob("*.png"):
        assert f"(assets/figures/{path.name})" in text
    assert "0.574311" in text and "0.498575" in text
    assert "falsified in Stage-1" not in text
    for name in data["runs"]:
        row = data["runs"][name]
        assert f"{row['full']['roc_auc']:.6f}" in text
        report = ROOT / "reports/experiments" / row["id"] / "experiment.md"
        assert f"{row['full']['roc_auc']:.6f}" in report.read_text(encoding="utf-8")
