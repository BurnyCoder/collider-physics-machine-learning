"""Use a saturated model to check the cell differences and fixed-jet intervals."""

import copy

import numpy as np
import pytest


def test_saturated_contrasts_and_repeated_rows_are_checked():
    from collider_ml.evaluation.factorial_estimates import aggregate
    from scripts.verify_factorial_scores import verify_contrasts

    y = np.array([0, 0, 1, 0, 1, 0, 1])
    rng = np.random.default_rng(42)
    blocks = [{k: rng.exponential(size=len(y)) for k in ("01", "11", "00", "10")} for _ in range(8)]
    result = aggregate(y, blocks)
    verify_contrasts(blocks, y, result)
    for k in ("C", "P", "CP", "P0", "joint"):
        bad = copy.deepcopy(result)
        bad["contrasts"][k]["values"].reverse()
        with pytest.raises(AssertionError):
            verify_contrasts(blocks, y, bad)
    bad = copy.deepcopy(result)
    bad["contrasts"]["CP"]["jet"]["se"] /= np.sqrt(8)
    with pytest.raises(AssertionError):
        verify_contrasts(blocks, y, bad)
    partial = aggregate(y, blocks[:7])
    verify_contrasts(blocks[:7], y, partial)
    with pytest.raises(ValueError):
        verify_contrasts(blocks[:7], y, dict(partial, tests=result["tests"]))
