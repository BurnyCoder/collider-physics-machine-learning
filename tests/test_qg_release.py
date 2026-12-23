"""The original QG result and the new validation-selected run have separate identities."""

import json
import runpy

import pytest
import torch

from collider_ml.evaluation.evidence import digest
from collider_ml.evaluation.qg_followup import RUN, configuration
from collider_ml.publication.data import ROOT
from collider_ml.training.control_fit import state_hash


def test_uploaded_model_is_bound_to_the_chosen_parameters(tmp_path):
    api = runpy.run_path(ROOT / "scripts/publish_study.py")
    path = tmp_path / "weights.pt"
    layer = torch.nn.Linear(2, 1)
    torch.save(dict(layer.state_dict()), path)
    expected = state_hash(layer)
    data = api["checked_state"](path, digest(path), expected_state=expected)
    assert data == path.read_bytes()
    with torch.no_grad():
        layer.bias.add_(1.)
    with pytest.raises(ValueError):
        api["checked_state"](path, digest(path), expected_state=state_hash(layer))


def test_only_the_announced_qg_fit_can_be_released(tmp_path):
    """The fit may be published before assessment, with no fabricated test scores."""
    api = runpy.run_path(ROOT / "scripts/publish_study.py")
    contents = api["qg_release"]
    assert contents({}) == ({}, {})
    prefix = "study/results/qg_followup/"
    history = tmp_path / "trajectory.npz"
    history.write_bytes(b"fixture")
    record = {
        "config": configuration(), "samples": [{"index": j} for j in range(8)],
        "weights_sha256": "a"*64, "selected_state": "b"*64,
        "trajectory_sha256": digest(history), "best_step": 5000,
        "total_steps": 100000, "validation_aucs": [.91] + [.90]*19,
        "states": ["b"*64] + ["c"*64]*19,
    }
    source = {
        prefix+"fit.json": json.dumps(record).encode(),
        prefix+"trajectory.npz": history.read_bytes(),
        "source_revision.txt": b"a"*40,
        "study/reports/model-cards/"+RUN+".md": b"model card",
    }
    objects, weights = contents(source)
    assert weights == {"model_weights.pt": record["weights_sha256"]}
    assert "test" not in json.loads(objects["examples.json"])
    assert json.loads(objects["config.json"]) == configuration()
    assert objects["README.md"] == b"model card"
    for bad in ({"total_steps": 5000}, {"config": dict(configuration(), run_id="different")},
                {"weights_sha256": "x"}, {"states": record["states"][::-1]},
                {"samples": []}, {"best_step": 10000}, {"trajectory_sha256": "e"*64}):
        with pytest.raises(ValueError):
            contents({**source, prefix+"fit.json": json.dumps({**record, **bad}).encode()})
    with pytest.raises(ValueError):
        contents({**source, prefix+"assessment.json": b"{}"})
    # Preserve the committed files exactly, including their newline representation.
    assert objects["fit.json"] == source[prefix+"fit.json"]



def test_qg_test_rows_are_not_repeated_in_the_public_table():
    from collider_ml.evaluation.qg_followup import REFERENCE, RUN
    from collider_ml.publication.data import METRICS

    entries = runpy.run_path(ROOT / "scripts/publish_study.py")["qg_rows"]
    raw = {"qg": {"transfer": None, "receipts": {}, "stages": ["fit"]}}
    assert entries(raw) == []
    a, b = [{k: float(i) for k in METRICS} for i in [1, 2]]
    q = raw["qg"]
    q["comparison"] = {"n": 50, "slim": b}
    q["stages"].append("comparison")
    assert entries(raw) == [["Slim", RUN, "qg_exp", "full", 50, *b.values()]]
    q.update(receipts={"m4a": {}}, transfer={"herwig": {"n": 48, "m4a": {"values": a}}})
    q["stages"].append("generator_m4a")
    assert entries(raw)[-1] == ["M4a", REFERENCE, "qg_herwig", "retained", 48, *a.values()]
    q["receipts"]["slim"] = {}
    q["transfer"]["herwig"]["slim"] = {"values": b}
    q["stages"].append("generator_slim")
    assert len(entries(raw)) == 3
    assert entries(raw)[-1] == ["Slim", RUN, "qg_herwig", "retained", 48, *b.values()]
