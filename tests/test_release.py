"""Guard model cards and uploads against mixing tasks, weights, recipes and scores."""

import json
import runpy
from pathlib import Path

import pytest
import torch

from collider_ml.publication.attribution import label
from collider_ml.publication.cards import DESCRIPTION, card, receipts
from collider_ml.publication.data import ROOT
from collider_ml.release import load_release, validate_candidate


def test_cards_match_study_and_distinguish_controls(study):
    assert 0 < len(DESCRIPTION) <= 150  # Limit enforced by the Hub collection API.
    for k, r in study["runs"].items():
        if k == "C1b":
            with pytest.raises(ValueError, match="reused"):
                card(study, k)
            continue
        text = card(study, k)
        assert label(k) in text and "Comparison on the same task" in text
        assert "https://arxiv.org/abs/2512.17011" in text
        if k not in ("M4a", "C1a"):
            assert "Left − right" in text and "95% paired range" in text
        if k == "C2":
            assert "https://arxiv.org/abs/1810.05165" in text
        if k in ("B1", "B2", "M2v3"):
            assert "training-records.md" in text
        if k == "M4a":
            assert ("## Pythia" in text) == ("comparison" in study["qg"])
            assert ("## Herwig" in text) == ("slim" in study["qg"]["receipts"])
        assert f"{r['full']['roc_auc']:.6f}" in text
        assert r["weights"]["revision"] in text
        assert r["weights"]["weights_sha256"] in text
        assert ("lorentz-equivariant" in text) == (k != "C2")
        assert ("Gluon" in text) == (k == "M4a")
        assert ("Negative control" in text) == (k == "C1a")
        assert "test" in text and "validation" in text
        assert "example_outputs.json" in text
        path = ROOT / f"reports/model-cards/{r['id']}.md"
        assert path.read_text(encoding="utf-8") == text
    assert len(receipts(study)) == 7


def test_refresh_requires_the_exact_prior_card_for_the_same_model(tmp_path):
    """A publisher-supplied commit and identical file bytes must agree before refresh."""
    api = runpy.run_path(ROOT / "scripts/upload_hf.py")
    previous = api["approved_previous"]
    card_file = tmp_path / "README.md"
    card_file.write_bytes(b"earlier")
    item = {"run": "one", "weight_revision": "a"*40, "card_sha256": "b"*64}
    old = {**item, "card_sha256": api["digest"](card_file)}
    assert previous(old, item, card_file)
    for changed in [{}, {**old, "run": "two"}, {**old, "weight_revision": "c"*40}]:
        assert not previous(changed, item, card_file)
    card_file.write_bytes(b"intervening edit")
    assert not previous(old, item, card_file)
    for bad in ["HEAD", "--help", "../main", "a"*39]:
        with pytest.raises(ValueError):
            api["previous_manifest"](bad)


def test_reject_bad_publications_before_network(tmp_path: Path):
    checkpoint = tmp_path / "best.pt"
    r = {
        "run_id": "unseen",
        "config": {"run_id": "unseen", "seed": 12, "dataset": "top"},
        "seed": 12,
        "dataset": "top",
        "best_step": 7,
        "samples": [{"index": 0}],
        "test_metrics": {"roc_auc": 0.6},
    }
    with pytest.raises(FileNotFoundError):
        validate_candidate("unseen", checkpoint, r)
    torch.save({"run_id": "unseen", "global_step": 8, "best_step": 7}, checkpoint)
    with pytest.raises(ValueError, match="identity"):
        validate_candidate("other", checkpoint, r)
    with pytest.raises(ValueError, match="digest"):
        validate_candidate("unseen", checkpoint, r)
    from collider_ml.evaluation.evidence import digest

    r["provenance"] = {"checkpoint_sha256": digest(checkpoint)}
    with pytest.raises(ValueError, match="step"):
        validate_candidate("unseen", checkpoint, r)
    r["config"]["seed"] = 19
    with pytest.raises(ValueError, match="identity"):
        validate_candidate("unseen", checkpoint, r)


def test_refuse_use_of_corrupted_release_before_deserialization(tmp_path, study):
    r = study["runs"]["C2"]
    folder = tmp_path / r["id"]
    folder.mkdir()
    (folder / "config.yaml").write_text(json.dumps(r["config"]))
    (folder / "model_weights.pt").write_bytes(b"Unrelated bytes")
    with pytest.raises(ValueError, match="digest"):
        load_release("C2", archive=tmp_path)
    with pytest.raises(ValueError, match="reused"):
        load_release("C1b", archive=tmp_path)


def test_publication_requires_matching_scores_and_rows(tmp_path):
    """Even a matching checkpoint cannot authenticate an unrelated score report."""
    import numpy as np

    from collider_ml.evaluation.evidence import digest, independent_metrics

    checkpoint = tmp_path / "best.pt"
    archive = tmp_path / "predictions.npz"
    targets = np.array([0, 0, 1, 1])
    logits = np.array([-1.0, 0.6, 0.1, 1.5])
    state = {"weight": torch.tensor([2.0])}
    torch.save(
        {"run_id": "test", "global_step": 7, "best_step": 7, "model_state": state}, checkpoint
    )
    np.savez(
        archive,
        test_targets=targets,
        test_logits=logits,
        test_indices=np.arange(4),
        test_panel_sha256="panel",
        run_id="test",
    )
    r = {
        "config": {"run_id": "test", "seed": 12, "dataset": "top"},
        "run_id": "test",
        "seed": 12,
        "dataset": "top",
        "best_step": 7,
        "samples": [
            {"index": 0, "true_label": 0, "pred_label": 0, "probabilities": [0.73106, 0.26894]}
        ],
        "provenance": {
            "checkpoint_sha256": digest(checkpoint),
            "predictions_sha256": digest(archive),
            "test_panel_sha256": "panel",
        },
        "test_metrics": independent_metrics(targets, logits, 1.0),
    }
    assert validate_candidate("test", checkpoint, r) == state
    r["test_metrics"]["roc_auc"] = 1.0
    with pytest.raises(ValueError, match="roc_auc"):
        validate_candidate("test", checkpoint, r)
    r["test_metrics"] = independent_metrics(targets, logits, 1.0)
    r["samples"][0]["true_label"] = 1
    with pytest.raises(ValueError, match="example"):
        validate_candidate("test", checkpoint, r)


def test_binary_example_tie_matches_metric_threshold():
    """A two-output classifier must use the same tie convention as the accuracy column."""
    from collider_ml.training.trainer import extract_sample_jet_predictions

    batch = {
        "labels": torch.tensor([1]),
        "indices": torch.tensor([0]),
        "part_p4": torch.tensor([[[2.0, 1.0, 0.0, 0.0]]]),
        "part_mask": torch.tensor([[True]]),
    }
    row = extract_sample_jet_predictions(batch, torch.zeros((1, 2)), ("QCD", "Top"))[0]
    assert row["pred_label"] == 1
    assert row["probabilities"] == [0.5, 0.5]


@pytest.mark.parametrize("scores, expected", [
    ([-1e-20], 0), ([[-1e-20]], 0), ([[0.0, -1e-20]], 0),
    ([[0.0, 0.0]], 1), ([[0.0, 1e-20, -1.0]], 1),
])
def test_example_decision_precedes_probability_rounding(scores, expected):
    """Small but ordered logits can round to the same probability even in FP64."""
    from collider_ml.training.trainer import extract_sample_jet_predictions

    batch = {
        "labels": torch.tensor([expected]),
        "indices": torch.tensor([9]),
        "part_p4": torch.tensor([[[2.0, 1.0, 0.0, 0.0]]]),
        "part_mask": torch.tensor([[True]]),
    }
    names = ("background", "signal", "other")
    row, = extract_sample_jet_predictions(batch, torch.tensor(scores), names)
    assert row["pred_label"] == expected
    assert row["pred_name"] == names[expected]
    assert row["pred_prob"] == row["probabilities"][expected]
