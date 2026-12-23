"""An epoch permutation check alone cannot detect swapped rows or balanced label swaps."""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from collider_ml.data.datasets import (
    JetCollator,
    ThreadedPrefetchLoader,
    WithinMacroBatchLengthSampler,
    build_synthetic_top_dataset,
)
from collider_ml.evaluation.qg_order import check_columns, columns, replay_order
from collider_ml.training.qg_fit import EpochBatches, load_states


def test_precommitted_targets_and_lengths():
    labels = np.array([0, 1, 0, 1], dtype="u1")
    lengths = np.array([11, 5, 5, 8], dtype="u1")
    locked = columns(labels, lengths)
    check_columns(labels, lengths, locked)
    for y, n in ((labels[::-1], lengths), (labels, lengths[::-1])):
        with pytest.raises(ValueError):
            check_columns(y, n, locked)
    for y, n in ((labels, lengths*0), (labels+1, lengths), (labels, lengths[:-1])):
        with pytest.raises(ValueError):
            columns(y, n)


def test_rederive_permutation_and_length_sort_including_row_ties(tmp_path):
    ds = build_synthetic_top_dataset(128, 172)
    # Force length ties and confirm that the original permutation breaks them.
    n = (1 + np.arange(len(ds)) % 5).astype("u1")
    sampler = WithinMacroBatchLengthSampler(n, 4, 4)
    base = DataLoader(ds, batch_sampler=sampler, collate_fn=JetCollator())
    loader = ThreadedPrefetchLoader(base, prefetch_count=3)
    batches = EpochBatches(loader, ds.labels, tmp_path, 0)
    torch.manual_seed(359)
    initial = torch.get_rng_state()
    for _ in range(2):
        for batch in batches:
            assert "labels" in batch and "indices" not in batch
    order = np.concatenate(batches.rows)
    states = load_states(tmp_path, 2)
    after = torch.get_rng_state()
    replay_order(order, n, states, 16)
    assert torch.equal(torch.get_rng_state(), after)
    # Each altered order still visits every training example exactly once.
    for bad in (order.reshape(2, -1)[:, ::-1].ravel(), np.roll(order, 128)):
        with pytest.raises(ValueError):
            replay_order(bad, n, states, 16)
    with pytest.raises(ValueError):
        replay_order(order, n, states[::-1], 16)
    with pytest.raises(ValueError):
        replay_order(order, n, states, 8)
    # On a restart require the same state, even for an incomplete epoch.
    with pytest.raises(ValueError):
        next(iter(EpochBatches(loader, ds.labels, tmp_path, 0)))
    torch.set_rng_state(initial)
    repeated = EpochBatches(loader, ds.labels, tmp_path, 0)
    list(repeated)
    np.testing.assert_array_equal(np.concatenate(repeated.rows), order[:len(ds)])
