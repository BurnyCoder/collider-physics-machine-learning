"""Distinguish observations, uncertainty and incomplete fits in the QG follow-up."""

from pathlib import Path

import pytest


@pytest.mark.parametrize("estimate,lo,hi,preferred,uncertain,contradicts", [
    (-.1, -.2, -.01, "M4a", False, False),
    (.1, .02, .2, "slim", False, True),
    (-.1, -.2, 0, "M4a", True, False),
    (.1, 0, .2, "slim", True, True),
    (0., -.2, .2, "tie", True, True),
])
def test_decision_is_loss_specific_and_does_not_turn_ties_into_support(
    estimate, lo, hi, preferred, uncertain, contradicts,
):
    from collider_ml.publication.qg import decision

    row = {"estimate": estimate, "ci95_low": lo, "ci95_high": hi}
    observed = decision(row)
    assert observed["lower"] == preferred
    assert observed["unresolved"] == uncertain
    assert observed["contradicts"] == contradicts
    assert decision(row, transport=True)["contradicts"] == (estimate <= 0)


def test_slim_card_distinguishes_frozen_parameters(monkeypatch, tmp_path):
    """A model can have fixed reference tensors in addition to the learned parameters."""
    from collider_ml.publication import qg_reports

    f = {
        "params": 1301, "trainable": 1190, "seed": 1, "total_steps": 8, "best_step": 4,
        "validation_aucs": [.7, .6], "prefix": 16, "samples": [], "weights_sha256": "a"*64, "code": "b"*40,
    }
    monkeypatch.setattr(qg_reports, "ROOT", tmp_path)
    qg_reports.card({"fit": f, "transfer": None, "receipts": {}})
    text = (tmp_path/f"reports/model-cards/{qg_reports.RUN}.md").read_text(encoding="utf-8")
    assert "1,190 trainable" in text and "1,301 total" in text
    assert "assessment pending" in text and "1,301 parameters were trained" not in text


def test_all_partial_releases_are_explicit_and_in_order():
    from collider_ml.publication.qg import phases

    names = ("fit", "comparison", "generator_m4a", "generator_slim")
    required = {
        "fit": ["trajectory.npz", "fit.json"],
        "comparison": ["predictions.npz", "draws.npz", "assessment.json", "comparison.json", "diagnostics.npz"],
        **{f"generator_{k}": [
            f"herwig_{k}_started.json", f"herwig_{k}.json", f"herwig_{k}.npz",
            f"generator_{k}.json", f"generator_{k}_draws.npz",
        ] for k in ("m4a", "slim")},
    }
    files = set()
    for i, stage in enumerate(names):
        assert phases(files) == names[:i]
        with pytest.raises(ValueError):
            phases(files | {required[stage][-1]})
        files.update(required[stage])
    assert phases(files) == names
    with pytest.raises(ValueError):
        phases(files-set(required["comparison"]))


def test_external_input_evidence_and_unfitted_count_baseline():
    from collider_ml.publication.qg import populations

    p = populations()
    for key in ("herwig", "pythia"):
        assert p[key]["n"] == 200_000
        assert p[key]["multiplicity"]["quark"]["n"] == 100_000
        assert p[key]["above_cap"] == 7
        assert p[key]["outside_pt"] == 0
    assert p["herwig"]["outside_y"] == 1
    assert p["pythia"]["outside_y"] == 3
    assert Path("reports/reviews/generator-plan.md").exists()
