"""Reproduce the input and kinematic checks in reports/reviews/cpu-methods.md without a fit."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from collider_ml.data.datasets import map_pdgid_to_qg_exp
from collider_ml.data.lorentz import pure_boost_matrix, rest_frame_boost_matrix
from collider_ml.models.lund_bias import compute_rest_frame_lund_features

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def test_archived_recipes_have_a_unique_matching_yaml():
    """Compare nested settings, including a disabled option, rather than only run names."""
    recipes = [yaml.safe_load(p.read_bytes()) for p in (ROOT / "configs").glob("*.yaml")]
    by_id = {cfg["run_id"]: cfg for cfg in recipes}
    assert len(by_id) == len(recipes)
    archived = list(RESULTS.glob("t1_*.json"))
    assert archived
    for path in archived:
        assert json.loads(path.read_bytes())["config"] == by_id[path.stem]


def test_archived_labels_masks_and_pid_conventions():
    """Check internal agreement of the release. Source files are a separate test."""
    splits = json.loads((RESULTS / "_split_audit.json").read_bytes())
    for task in ("top", "qg_exp"):
        record = splits[task]
        for field, value in record["exact"].items():
            assert record["rounded"][field] == record["capped_rounded"][field] == value
        path = RESULTS / "frozen" / f"{task}.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["panel_sha256"]
        with np.load(path, allow_pickle=False) as panel:
            for name in ("val", "test"):
                y, keep = panel[name + "_y"], panel[name + "_keep"]
                assert np.isin(y, [0, 1]).all() and keep.dtype == bool and keep.shape == y.shape
                assert np.bincount(y.astype(int)).tolist() == record["splits"][name]["class_counts"]
                assert keep.sum() == record["rounded"][name + "_retained"]
            assert np.count_nonzero(panel["test_length"] > 128) == record["splits"]["test"]["over_128"]
            assert np.count_nonzero(panel["test_train"]) == record["rounded"]["train_test"]
    # Columns follow the local order. Compare against the explicit species lists in
    # https://github.com/jet-universe/particle_transformer/blob/2925bdb249e8ef78560cc2b9b651eda3615da8c7/utils/convert_qg_datasets.py#L78-L92
    groups = ({22}, {211, 321, 2212}, {130, 2112}, {11}, {13})
    positive = {211, 321, 2212, -11, -13}
    codes = np.array(sorted(map(int, splits["qg_exp"]["pdg_ids"])))
    indicators = np.array([[abs(code) in group for group in groups] for code in codes])
    assert (indicators.sum(axis=1) == 1).all()
    charges = [int(code in positive) - int(-code in positive) for code in codes]
    np.testing.assert_array_equal(map_pdgid_to_qg_exp(codes), np.column_stack((indicators, charges)))


def test_mixed_mass_rest_features_against_direct_pair_squares():
    """Check massive and lightlike pairs using the metric in https://pdg.lbl.gov/2026/reviews/rpp2026-rev-kinematics.pdf."""
    jet = torch.tensor([[[5, 3, 0, 0], [4, -3, 0, 0], [3, 0, 3, 0], [3, 0, -3, 0]]], dtype=torch.float64)
    metric = torch.diag(jet.new_tensor([1, -1, -1, -1]))
    boost = pure_boost_matrix(jet.new_tensor([0.3, 0.4, 0.5]))
    torch.testing.assert_close(boost.T @ metric @ boost, metric)
    mask = torch.ones((1, 4), dtype=torch.bool)
    frames = []
    for p in (jet, jet @ boost.T):
        total = p.sum(1)
        rest = rest_frame_boost_matrix(total)[0] @ total[0]
        torch.testing.assert_close(rest, jet.new_tensor([15, 0, 0, 0]))
        features, valid = compute_rest_frame_lund_features(p, mask, smooth_floors=True)
        assert torch.equal(valid[0], ~torch.eye(4, dtype=torch.bool))
        pair = p[0, :, None, :] + p[0, None, :, :]
        direct = ((pair @ metric) * pair).sum(-1)
        raw = features[0].exp() - jet.new_tensor([1, 1e-3, 1e-3, 1e-3, 1e-3])
        torch.testing.assert_close(raw[..., 0][valid[0]], direct[valid[0]])
        # Back-to-back first pair with energy 9 in a jet of mass 15.
        torch.testing.assert_close(raw[0, 1], jet.new_tensor([81, 2, 8, 4 / 9, 9 / 15]))
        frames.append(features)
    torch.testing.assert_close(*frames)


def test_pair_features_rotate_permute_and_ignore_masked_particles():
    """A quarter turn preserves angles. Reordering particles permutes both matrix indices."""
    jet = torch.tensor([[[6, 2, 1, 1], [4, -2, 1, 2], [3, 0, -2, 1]]], dtype=torch.float64)
    visible = torch.ones((1, 3), dtype=torch.bool)
    base, pairs = compute_rest_frame_lund_features(jet, visible, smooth_floors=True)
    rotation = jet.new_tensor([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    order = [1, 2, 0]
    padded = torch.cat([jet[:, order] @ rotation.T, jet.new_tensor([[[100, 0, 0, 100]]])], 1)
    mask = torch.tensor([[True, True, True, False]])
    actual, valid = compute_rest_frame_lund_features(padded, mask, smooth_floors=True)
    torch.testing.assert_close(actual[:, :3, :3], base[:, order][:, :, order])
    assert torch.equal(valid[:, :3, :3], pairs[:, order][:, :, order])
    assert not valid[:, 3].any() and not valid[:, :, 3].any()
    assert not actual[~valid].any()


def test_small_positive_mass_can_still_trigger_the_identity_fallback():
    """Below the numerical mass floor, a physical rest frame may exist but be unused."""
    p = torch.tensor([[1.0, 0, 0, 1 - 1e-12], [1, 0, 0, 1], [0, 0, 0, 0]], dtype=torch.float64)
    assert 0 < (p[0, 0] ** 2 - p[0, 3] ** 2).item() < 1e-10
    expected = torch.eye(4, dtype=p.dtype).expand(len(p), -1, -1)
    torch.testing.assert_close(rest_frame_boost_matrix(p), expected)
