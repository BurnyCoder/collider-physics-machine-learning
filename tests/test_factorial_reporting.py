"""Make incomplete blocks visible without silently issuing a confirmatory verdict."""

import numpy as np
import pytest


def test_status_is_distinct_from_the_assessed_contrasts():
    from collider_ml.evaluation.factorial_estimates import aggregate
    from collider_ml.publication.early import findings, resource_summary

    y = np.tile([0, 1], 10)
    zero = {"00": np.ones(20), "10": np.full(20, .8), "01": np.ones(20), "11": np.full(20, .7)}
    pending = {"records": [], "analysis": aggregate(y, []), "total": 32, "steps": 2500}
    assert "0/32" in findings(pending)
    partial = {**pending, "records": [{}]*31, "analysis": aggregate(y, [zero]*7)}
    assert "31/32" in findings(partial)
    assert "withheld" in findings(partial)
    assert "Holm" not in findings(partial)
    result = {**pending, "records": [{}]*32, "analysis": aggregate(y, [zero]*8)}
    text = findings(result)
    assert "Holm" in text and "−0.250000" in text
    assert "decreased" in text
    assert "withheld" not in text
    # Elapsed time sums and peaks should use the whole record, including the first cells.
    result["records"] = [dict(seconds=12., peak=2., ram=29.), dict(seconds=22., peak=3., ram=22.)]
    r = resource_summary(result)
    assert r["seconds"] == 34. and r["peak"] == 3. and r["ram"] == 29.
    assert r["remaining_seconds"] == pytest.approx((32-2)*17.)


def test_no_automatic_claim_from_the_sign_of_the_point_estimate():
    from collider_ml.evaluation.factorial_estimates import aggregate
    from collider_ml.publication.early import findings

    better = {"00": np.ones(8), "10": np.zeros(8), "01": np.ones(8), "11": np.zeros(8)}
    worse = {k: 1-v for k, v in better.items()}
    y = np.tile([0, 1], 4)
    d = {"total": 32, "steps": 2500, "records": [{}]*32}
    summary = findings({**d, "analysis": aggregate(y, [better]*5+[worse]*3)})
    assert "−0.250000" in summary and "unresolved" in summary
    assert "decreased" not in summary
    summary = findings({**d, "analysis": aggregate(y, [worse]*8)})
    assert "increased" in summary and "contradicts" in summary
