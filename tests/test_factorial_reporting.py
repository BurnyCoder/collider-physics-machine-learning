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



def test_readme_uses_the_same_seed_for_the_control_and_all_three_comparisons():
    """A pending control must never fall back to another seed's measured loss."""
    from collider_ml.publication.early_comparisons import matched, mean_scores

    def cell(seed, arm, loss):
        return {"seed": seed, "arm": arm, "seconds": 720,
                "values": {"nll": loss, "accuracy": .5+loss/10, "roc_auc": .82,
                           "r50": 26., "r30": 61., "ece_raw": .07}}

    d = {"seeds": [17, 15, 11], "analysis": {"complete_blocks": 1}, "records": [
        cell(17, "11", .41), cell(17, "00", .5), cell(17, "10", .6), cell(17, "01", .5),
        cell(15, "00", .9), cell(15, "10", .75),
    ]}
    lines = matched(d).splitlines()
    assert len(lines) == 5
    assert "11 both (ours)" in lines[0] and "00 neither (our control)" in lines[0]
    assert "10 coupling (ours)" in lines[0] and "01 pair bias (ours)" in lines[0]
    assert "**0.410000**" in lines[2] and "−0.090000" in lines[2] and "+0.100000" in lines[2]
    assert "Equal" in lines[2] and "−0.150000" in lines[3] and lines[3].count("Pending") == 2
    assert lines[4].count("Pending") == 4
    # Incomplete blocks must not tilt the means. Lower loss and higher accuracy
    # favor different methods in the same fixture.
    summary = mean_scores(d)
    def row(text):
        return next(t for t in summary.splitlines() if t.startswith("| "+text))
    assert "**0.410000**" in row("NLL") and "0.500000" in row("NLL")
    assert "0.900000" not in row("NLL") and "0.750000" not in row("NLL")
    assert "**56.000%**" in row("Accuracy") and "55.000%" in row("Accuracy")
    assert "0.820000" in row("AUC") and "**" not in row("AUC")
    assert "0.200 h" in row("Time")
    d["records"].append(cell(11, "11", .1))
    last = matched(d).splitlines()[-1]
    assert "0.100000" in last and "**" not in last and "−0.400000" not in last
    d["records"].append(cell(11, "11", .2))
    with pytest.raises(ValueError):
        matched(d)


def test_no_early_winner_without_a_comparator_or_a_complete_block():
    from collider_ml.publication.early_comparisons import matched, mean_scores

    d = {"seeds": [17], "analysis": {"complete_blocks": 0}, "records": []}
    assert matched(d).count("Pending") == 4
    assert not mean_scores(d)
    d["analysis"]["complete_blocks"] = 1
    with pytest.raises(ValueError):
        mean_scores(d)


def test_observer_labels_preserve_both_seed_and_method():
    from collider_ml.publication.resource_report import name

    assert "1491883002" in name("early-01")
    assert "ours" in name("early-01") and "control" in name("early-02")
    assert "1592698377" in name("early-05") and "control" in name("early-05")
    assert "M4a" in name("qg-m4a")
    assert "Top" in name("top-replay")
    with pytest.raises(ValueError):
        name("early-33")


def test_reproduction_distinguishes_changed_logits_from_changed_decisions():
    from collider_ml.publication.early_reports import replay_report, replay_summary

    assert not replay_summary({})
    row = {
        "n": 32000, "same_rows": 31999, "changed_decisions": 0, "probability": {"max": 2e-6},
        "inspect_rows": [], "saved_auc": .90, "replayed_auc": .89,
    }
    data = {"replay": {"runs": {"run": row}, "revision": "b"*40, "device": "CPU", "torch": "test"},
            "records": [{"cell": 1, "id": "run", "seed": 291, "arm": "11"}]}
    text = replay_report(data)
    assert "31,999" in text and "32,000" in text and "0.900000" in text and "0.890000" in text
    assert "decisions changed" in text and "b"*40 in text
    assert "31,999" in replay_summary(data)


def test_stricter_panel_retains_all_controls_and_exposes_a_sign_change():
    from collider_ml.evaluation.factorial_truth import sensitivity
    from collider_ml.publication.early_sensitivity import compact, direction_limit, paired

    a = np.array([.5, .5, .5, .5, 5.])
    b = np.ones(5)
    cells = {(17, "11"): b, (17, "00"): a, (17, "10"): b, (17, "01"): a, (80, "11"): 10*a}
    extra = sensitivity(np.arange(5) < 4, cells, seeds=(17, 80))
    extra["exposure"] = {"original": [2, 3], "kept": [2, 2], "removed_train": 1, "removed_val": 0}
    d = {"seeds": [17, 80], "sensitivity": extra, "analysis": {"complete_blocks": 1}}
    text = compact(d)
    assert "00 neither (our control)" in text and "11 both (ours)" in text
    assert "1.400000" in text and "0.500000" in text and "1.000000" in text
    assert "−0.400000" in text and "+0.500000" in text
    assert "14.000000" not in text and "5.000000" not in text
    assert "original panel only" in direction_limit(d)
    body = paired(d)
    assert "14.000000" in body and "5.000000" in body
    assert "Pending" in body
    assert "Holm" not in body
