"""Exercise the audit on hand-checkable examples before using the study arrays."""

import numpy as np
import pytest

from collider_ml.publication.early_comparisons import joint_wins
from collider_ml.publication.verification import classify, disagreement


def test_ties_and_discordant_directions():
    """Zero margin chooses class one. AUC gives a positive-negative tie half credit."""
    y = np.array([0, 0, 1, 1])
    correct, values = classify(y, np.array([[0, -1], [0, 0], [1, 1], [1, 2]]))
    assert values["accuracy"] == .75 and values["roc_auc"] == .875
    assert disagreement(correct, np.array([True, True, False, False])) == (2, 1)
    with pytest.raises(ValueError):
        classify(y, np.full((4, 2), np.nan))


def test_strict_wins_exclude_ties_and_incomplete_blocks():
    """Incomplete seeds may not enter the denominator or change the numerator."""
    runs = [
        {"seed": seed, "arm": arm, "values": {"nll": loss}}
        for seed, losses in enumerate(([2, 2, 2, 1], [2, 2, 2, 2], [2, 2, 2]))
        for arm, loss in zip(("00", "10", "01", "11"), losses, strict=False)
    ]
    assert joint_wins({"seeds": [0, 1, 2], "records": runs, "analysis": {"complete_blocks": 2}}) == 1
