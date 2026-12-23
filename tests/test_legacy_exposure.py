"""Hand check the implied order against the PyTorch loader on a small training set."""

from itertools import chain

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from collider_ml.data.datasets import WithinMacroBatchLengthSampler
from collider_ml.evaluation.legacy_exposure import history, passes, simulate


def test_a_partial_restart_extends_the_displayed_epoch():
    plan = passes(10, 4, 4, [1])
    assert plan == [(1, 1, 1), (2, 3, 1), (4, 4, 2)]
    assert passes(10, 4, 4, []) == [(1, 2, 1), (3, 4, 2)]
    train = [[s, .1, .003] for s in range(1, 5)]
    val = [{"step": 2}, {"step": 4}]
    logs = {"training": train, "validation": val, "resumed_at": [1]}
    labels = {"training": [1, 1, 1, 2], "validation": [1, 2]}
    assert history(10, 4, logs, labels) == [3]
    labels["training"][2] = 2
    with pytest.raises(ValueError, match="epoch"):
        history(10, 4, logs, labels)
    for bad in ([0], [1, 1], [4], [6]):
        with pytest.raises(ValueError):
            passes(10, 4, 4, bad)


def test_loader_state_supports_more_than_one_order():
    """Simulate a restart after one update and two validation iterators."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(19)
        start = torch.get_rng_state()
        indices = TensorDataset(torch.arange(10))
        batch = WithinMacroBatchLengthSampler(np.arange(10), 2, 2)
        loader = DataLoader(indices, batch_sampler=batch)
        # Replacing an iterator draws the base seed again even with zero workers.
        iterator = iter(loader)
        used = []
        for step in range(1, 5):
            if step in (2, 4):
                iterator = iter(loader)
            used.extend(chain(next(iterator)[0].tolist(), next(iterator)[0].tolist()))
            if step % 2 == 0:
                list(DataLoader(indices, batch_size=10))
        end = torch.get_rng_state()
    before = torch.get_rng_state()
    lengths, visits, state = simulate(10, 4, 4, [1], [2, 4], start)
    assert torch.equal(state, end)
    assert lengths == [4, 8, 4]
    np.testing.assert_array_equal(visits, np.bincount(used, minlength=10))
    _, altered, same = simulate(10, 4, 4, [1], [2, 4], start, shift=True)
    assert torch.equal(same, end) and not np.array_equal(visits, altered)
    _, _, continuous = simulate(10, 4, 4, [], [2, 4], start)
    assert not torch.equal(continuous, end)
    assert torch.equal(torch.get_rng_state(), before)




def test_a_counterfeit_histogram_or_changed_restart_cannot_be_published():
    """Reject both a bad aggregate and a telemetry record incompatible with its epoch."""
    import json

    from collider_ml.publication.data import ROOT, read
    from collider_ml.publication.exposure import verified

    d = json.loads((ROOT / "site/data.json").read_bytes())
    records = read("_top_epochs")
    assert verified(d, records)["M2v3"]["agrees"]
    records["B2"]["reconstruction"]["visits"][-1] += 1
    with pytest.raises(ValueError):
        verified(d, records)
    d["logs"]["M2v3"]["resumed_at"] = []
    with pytest.raises(ValueError):
        verified(d, read("_top_epochs"))
