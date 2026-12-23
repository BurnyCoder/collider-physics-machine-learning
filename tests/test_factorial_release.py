"""An early validation checkpoint must remain bound to its matching architecture and seed."""

import hashlib
import json
import runpy

import pytest

from collider_ml.evaluation.factorial import config
from collider_ml.publication.data import ROOT


def test_bind_validation_weights_to_the_exact_cell_and_preserve_every_previous_model():
    api = runpy.run_path(ROOT/"scripts/publish_study.py")
    build = api["factorial_release"]
    assert build({}) == ({}, {})
    prefix = "study/results/early_top/"
    payload = {
        "source_revision.txt": b"a"*40, "study/reports/model-cards/early-top.md": b"card",
        prefix+"inputs.npz": b"input", prefix+"cell-01.npz": b"output",
    }
    meta = {
        "cell": 1, "config": config(1), "step": 2500, "samples": [{"index": j} for j in range(8)],
        "weights_sha256": "b"*64, "final_state": "c"*64,
        "inputs_sha256": hashlib.sha256(b"input").hexdigest(),
        "arrays_sha256": hashlib.sha256(b"output").hexdigest(),
    }
    target = prefix+"cell-01.json"
    payload[target] = json.dumps(meta).encode()
    objects, weights = build(payload)
    run = config(1)["run_id"]
    assert weights == {run+"/model_weights.pt": meta["weights_sha256"]}
    assert json.loads(objects[run+"/config.json"]) == config(1)
    assert json.loads(objects[run+"/fit.json"]) == meta
    assert json.loads(objects[run+"/examples.json"]) == meta["samples"]
    assert objects["README.md"] == b"card"
    for altered in (
        {"cell": 2}, {"step": 2600}, {"config": config(2)}, {"weights_sha256": "new"},
        {"samples": []}, {"arrays_sha256": "c"*64}, {"inputs_sha256": "d"*64},
    ):
        with pytest.raises(ValueError):
            build({**payload, target: json.dumps({**meta, **altered}).encode()})
    for extra in ("cell-02.npz", "cell-03.json", "cell-33.npz"):
        with pytest.raises(ValueError):
            build({**payload, prefix+extra: b"bad"})
