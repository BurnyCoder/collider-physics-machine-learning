"""A training trace can establish progress, never a new benchmark result."""

import json

from collider_ml.publication.data import ROOT
from collider_ml.publication.reports import config_tables


def test_distinguish_partial_and_planned():
    """Run the actual matrix generator on the archived study without loading any weights."""
    data = json.loads((ROOT / "site/data.json").read_bytes())
    _, table = config_tables(data)
    partial = json.loads((ROOT / "results/_partial_top.json").read_bytes())
    lines = table.splitlines()
    a3 = next(line for line in lines if "t1_a3_reg_no_lund_bias" in line)
    a1 = next(line for line in lines if "t1_a1_reg_no_coupled_glu" in line)
    assert f"Partial log through {partial['last_training_step']:,}" in a3
    assert "Planned" in a1 and "Partial" not in a1
    assert partial["last_validation_step"] < partial["last_training_step"]
    assert partial["run_id"] not in {row["id"] for row in data["runs"].values()}


def test_followup_has_its_own_endpoint_and_no_validation(tmp_path):
    """The training endpoint of a second attempt cannot inherit an earlier validation."""
    import runpy

    extract = runpy.run_path(str(ROOT / "scripts/archive_partial_top.py"))
    record = json.loads((ROOT / "results/_partial_top_followup.json").read_bytes())
    assert record["run_id"] == extract["FOLLOWUP"]
    assert record["validation"] == [] and record["last_validation_step"] is None
    log = tmp_path / record["log"]
    log.write_text(json.dumps({**record["training_endpoint"], "loss_total": 1.0}))
    parsed = extract["snapshot"](tmp_path, followup=True)
    assert parsed["last_validation_step"] is None
    assert parsed["last_training_step"] == record["last_training_step"]
    matrix = (ROOT / "reports/runs.md").read_text(encoding="utf-8")
    assert record["run_id"] in matrix and f"{record['last_training_step']:,}" in matrix
    assert "no logged validation" in matrix
