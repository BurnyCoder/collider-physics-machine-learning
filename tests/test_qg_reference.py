"""Check the frozen generator comparison with a second implementation."""

from copy import deepcopy

import numpy as np
import pytest

from collider_ml.evaluation.generator import evaluate
from scripts.verify_qg_scores import check, score, threshold


def test_ties_have_distinct_roc_and_fixed_cut_conventions():
    """Half a tied signal group enters the ROC point. A real cut accepts all ties."""
    y = np.repeat([1, 0], 4)
    z = np.array([3, 2, 2, -1, 2, 2, 0, -1])
    values = score(y, z, 1)
    assert values["accuracy"] == .5
    assert values["roc_auc"] == 10.5 / 16
    assert values["r50"] == 4 and values["r30"] == 8
    cut = threshold(y, z, 50)
    assert cut == 2 and sum((z >= cut) & (y == 1)) == 3


def test_reference_rejects_lost_pairing_and_refitting_a_cut():
    """Even a permutation that preserves one marginal distribution must fail."""
    rng = np.random.default_rng(99)
    y = np.array([0, 1, 1, 0, 0, 1, 1, 0, 1, 1])
    methods = {"m4a": 1.33, "slim": .89}

    def models():
        return {k: rng.normal(size=(len(y), 2)) for k in methods}

    validation = (y, models())
    panels = {k: (y, rng.integers(1, 133, len(y)), models()) for k in ("pythia", "herwig")}
    report, draws = evaluate(validation, panels, methods, repeats=11)

    def verify(expected, vectors):
        check(validation, panels, methods, expected, vectors, repeats=11)

    verify(report, draws)
    wrong = deepcopy(draws)
    wrong["herwig_slim_nll"] = wrong["herwig_slim_nll"][::-1]
    with pytest.raises(AssertionError):
        verify(report, wrong)
    for field in ("quark", "gluon"):
        changed = deepcopy(report)
        changed["cuts"]["m4a"]["30"]["herwig"][field]["pass"] += 1
        with pytest.raises(AssertionError):
            verify(changed, draws)
    changed = deepcopy(report)
    changed["changes"]["paired"]["intervals"]["nll"]["estimate"] *= -1
    with pytest.raises(AssertionError):
        verify(changed, draws)
