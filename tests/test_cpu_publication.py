"""Protect the distinction between ROC interpolation, cut transfer and calibration."""

import json

from collider_ml.publication.data import ROOT


def test_generator_cut_and_roc_claims_have_distinct_scopes():
    """The same fitted classifiers report two different operating-point analyses."""
    data = json.loads((ROOT / "site/data.json").read_bytes())
    qg = data["qg"]
    for model in ("m4a", "slim"):
        assert qg["transfer"]["pythia"][model]["values"] == qg["comparison"][model]
        for key, cut in qg["transfer"]["cuts"][model].items():
            assert cut["herwig"]["quark"]["estimate"] != int(key) / 100
    article = (ROOT / "paper/generated/input_diagnostics.tex").read_text(encoding="utf-8")
    assert "recomputed on each test ROC" in article
    assert "do not refit temperature or vary cuts" not in article


def test_unchanged_qg_rows_do_not_imply_identical_calibration():
    """The filtered M4a temperature was optimized separately on the same labels and scores."""
    data = json.loads((ROOT / "site/data.json").read_bytes())
    m = data["runs"]["M4a"]
    assert m["full_n"] == m["filtered_n"]
    assert m["full"]["nll"] == m["filtered"]["nll"]
    assert m["full"]["val_temperature"] != m["filtered"]["val_temperature"]
    assert m["full"]["nll_temp_scaled"] != m["filtered"]["nll_temp_scaled"]
    card = (ROOT / "reports/model-cards" / f"{m['id']}.md").read_text(encoding="utf-8")
    assert "same validation rows" in card
