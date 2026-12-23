"""Small enumerated cases for the global AUC after permutations within bins."""

from itertools import permutations, product

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score


@pytest.mark.parametrize("block", [
    [0]*7, [1, 0, 0, 1, 2, 2, 3], [0, 0, 0, 1, 1, 1, 1], list(range(7)),
])
@pytest.mark.parametrize("scores", [[6, 1, 4, 4, 5, 6, 7], [3]*7, [1, 5, 0, 2, 3, 6, 4]])
def test_permutation_moments_match_every_possible_assignment(block, scores):
    """Enumerate the conditional reference directly, including singleton and pure bins."""
    from collider_ml.evaluation.control_ranks import moments

    y = np.array([0, 0, 1, 1, 1, 1, 0])
    groups = [np.flatnonzero(block == g) for g in np.unique(block)]
    out = []
    for assignment in product(*(set(permutations(y[idx])) for idx in groups)):
        shuffled = y.copy()
        for idx, values in zip(groups, assignment, strict=True):
            shuffled[idx] = values
        out.append(roc_auc_score(shuffled, scores))
    result = moments(y, np.asarray(scores), np.asarray(block))
    assert result["observed"] == pytest.approx(roc_auc_score(y, scores))
    assert result["mean"] == pytest.approx(np.mean(out), abs=1e-14)
    assert result["sd"] == pytest.approx(np.std(out), abs=1e-14)
    assert result["residual"] == pytest.approx(result["observed"] - result["mean"])


def test_global_ranks_across_pure_bins_must_be_retained():
    from collider_ml.evaluation.control_ranks import moments

    y = np.array([0, 0, 1, 1, 1])
    score = np.array([.1, .2, .3, .2, .5])
    result = moments(y, score, np.array([1, 2, 1, 2, 3]))
    assert result["observed"] == 5.5/6
    assert result["mean"] == pytest.approx(4/6)
    assert result["sd"] == pytest.approx(1.5/6)
    assert result["bins"] == 3 and result["pure"] == 1 and result["exchangeable_rows"] == 4


@pytest.mark.parametrize("which", ["labels", "constant", "block", "score", "shape", "short"])
def test_malformed_inputs_are_rejected(which):
    from collider_ml.evaluation.control_ranks import moments

    y = np.array([1, 0, 1])
    score = np.array([4., 1., 5.])
    block = np.array([4., 4., 1.])
    if which == "labels":
        y[1] = -1
    elif which == "constant":
        y[:] = 1
    elif which == "block":
        block[0] = np.nan
    elif which == "score":
        score[0] = np.inf
    elif which == "shape":
        y = y[:, None]
    else:
        score = score[:2]
    with pytest.raises(ValueError):
        moments(y, score, block)

def test_fixed_partitions_use_capped_counts_and_mass_bin_edges():
    """Only the first two jets share both coarse covariate bins."""
    from collider_ml.evaluation.control_ranks import analyze

    y = np.array([0, 1, 0, 1, 1])
    z = np.array([0., .3, .2, .4, .4])
    count = np.array([5, 9, 9, 10, 128], dtype="u1")
    mass = np.array([0., 9.99, 10., 10., 19.])
    out = analyze(y, mass, count, {"a": z, "b": -z})
    assert out["groups"]["mass"]["bins"] == 2
    assert out["groups"]["count"]["bins"] == 4
    assert out["groups"]["joint"] == {"bins": 4, "pure": 3, "exchangeable_rows": 2}
    for group in out["groups"]:
        m, n = [out["states"][key][group] for key in ("a", "b")]
        assert m["mean"]+n["mean"] == pytest.approx(1.)
        assert m["sd"] == pytest.approx(n["sd"])
    with pytest.raises(ValueError):
        analyze(y, mass, count+1, {"a": z})



@pytest.mark.parametrize("defect", ["omission", "duplicate", "changed", "nan", "wrong_partition", "bad_max"])
def test_reference_must_cover_every_result_once(defect):
    from csv import DictReader

    from collider_ml.publication.data import RESULTS, read
    from collider_ml.publication.rank_report import crosscheck

    report = read("controls/ranks")
    with (RESULTS / "controls/rank_crosscheck.tsv").open() as stream:
        values = list(DictReader(stream, delimiter="\t"))
    assert crosscheck(report, values)["checks"] == len(report["states"]) * len(report["groups"])
    if defect == "omission":
        values.pop()
    elif defect == "duplicate":
        values[-1] = values[0]
    else:
        key, value = {"changed": ("observed", "0.5"), "nan": ("mean", "nan"),
                      "wrong_partition": ("scheme", "strange"), "bad_max": ("max_abs_error", "-1")}[defect]
        values[0][key] = value
    with pytest.raises(ValueError):
        crosscheck(report, values)


def test_prediction_must_preserve_misses_and_ties():
    from collider_ml.publication.data import read
    from collider_ml.publication.rank_report import final_rows, summary

    report = read("controls/ranks")
    rows = final_rows(report)
    assert len(rows) == 9
    for i, row in enumerate(rows):
        row["joint"]["residual"] = (row["observed"]-.5) * (1 if i == 2 else 1.1 if i == 3 else .5)
    assert "7 of 9" in summary(report)
    assert "3, 4" in summary(report)
