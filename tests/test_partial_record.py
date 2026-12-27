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
