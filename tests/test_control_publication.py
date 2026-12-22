"""Prevent missing controls, wrong interval interpretations and accidental optimizer uploads."""

import json
import runpy

import pytest
import torch

from collider_ml.evaluation.controls import CELLS, STEPS, identity
from collider_ml.evaluation.evidence import digest
from collider_ml.publication import control_reports as reports
from collider_ml.publication.data import ROOT


def test_the_common_seed_pair_is_never_counted_as_two_trajectories():
    def case(i, auc, chosen, diff):
        seed, perm = CELLS[i - 1]
        return {
            "cell": i,
            "config": {"seed": seed, "data": {"control_seed": perm}},
            "selection": {"selected": chosen},
            "assessment": {"2000": {"roc_auc": auc}, "selected_minus_final": {"estimate": diff}},
        }

    c = {
        "records": [case(1, 0.492, 2000, 0), case(2, 0.485, 1000, -0.01), case(6, 0.62, 1000, 0.1)]
    }
    s = reports.summary(c)
    assert "3 assessments" in s and s.count("1/2 final") == 2
    assert "raised B AUC in 1, lowered it in 1" in s
    assert "recurred" in s
    assert not reports.outside(0.49) and not reports.outside(0.51)
    first = reports.summary({"records": c["records"][:1]})
    assert first.count("0.4920") == 1 and "1 assessment complete" in first


def test_current_publication_contains_the_full_control_schedule():
    c = reports.verified_controls()
    assert [r["run_id"] for r in c["schedule"]] == [identity(i) for i in range(1, len(CELLS) + 1)]
    report = (ROOT / "reports/reviews/validation-controls.md").read_text(encoding="utf-8")
    assert reports.summary(c) in report
    for r in c["records"]:
        record = ROOT / f"reports/experiments/{r['run_id']}/experiment.md"
        assert record.exists()
        if "assessment" in r:
            assert f"{reports.endpoint(r)['roc_auc']:.6f}" in report
    if c["records"]:
        card = ROOT / "reports/model-cards/validation-controls.md"
        assert card.read_text(encoding="utf-8").strip() == reports.card(c).strip()


def test_exclude_optimizer_or_unregistered_state(tmp_path):
    code = runpy.run_path(ROOT / "scripts/publish_study.py")
    path = tmp_path / "weights.pt"
    torch.save({"tensor": torch.ones(3)}, path)
    assert code["checked_state"](path, digest(path)) == path.read_bytes()
    with pytest.raises(ValueError):
        code["checked_state"](path, "other")
    torch.save({"model_state": {}, "optimizer": []}, path)
    with pytest.raises(ValueError, match="tensor-only"):
        code["checked_state"](path, digest(path))
    run = identity(1)
    r = {
        "cell": 1,
        "run_id": run,
        "config": {
            "run_id": run,
            "seed": 42,
            "data": {"control_seed": 1337, "shuffle_labels": True},
        },
        "arrays": {},
        "selection_examples": {"0": [{"index": 0}]},
        "weights_sha256": {str(s): "x" for s in STEPS},
    }
    payload = {
        f"study/results/controls/{run}.json": json.dumps(r).encode(),
        "study/reports/model-cards/validation-controls.md": b"card",
        "source_revision.txt": b"commit",
    }
    with pytest.raises(ValueError, match="Unverified"):
        code["control_release"](payload)
