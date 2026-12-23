"""Read what a visitor actually sees, independently of the Markdown generator."""

import json
import re

import pytest

from collider_ml.publication.data import COHORT, ROOT

RESULTS = ROOT/"results"
METRICS = {
    "Accuracy": "accuracy", "AUC": "roc_auc", "NLL": "nll", "NLL(T)": "nll_temp_scaled",
    "R50": "r50", "R30": "r30", "Brier": "brier", "ECE": "ece_raw", "ECE(T)": "ece_temp_scaled",
    "Time": "elapsed_sec",
}


def read(name):
    return json.loads((RESULTS/(name+".json")).read_bytes())


def observed(text, exact, metric):
    """Check both numerical precision and the distinction between percentages and points."""
    displayed = float(text.strip("*").removesuffix("%").split()[0])
    factor = {"Accuracy": 100, "Time": 1/3600}.get(metric, 1)
    places = 2 if metric in {"R30", "R50"} else 3 if metric in {"Accuracy", "Time"} else 6
    assert displayed == pytest.approx(exact*factor, abs=.50001*10**-places)
    assert (displayed > 0) - (displayed < 0) == (exact > 0) - (exact < 0)


def check_row(cells, left, right, intervals, labels):
    tag, a, b, delta, bounds, verdict = cells
    metric, arrow = tag.split()
    high = metric in {"Accuracy", "AUC", "R50", "R30"}
    assert arrow == ("↑" if high else "↓")
    key = METRICS[metric]
    x, y = left[key], right[key]
    for text, value in zip([a, b, delta], [x, y, x-y], strict=True):
        observed(text, value, metric)
    if metric == "Accuracy":
        assert "%" in a and "%" in b and delta.endswith(" pp")
    assert [v.startswith("**") for v in (a, b)] == ([x > y, x < y] if high else [x < y, x > y])
    if key not in intervals:
        assert bounds == "—" and verdict == "Descriptive"
        return
    raw = intervals[key]
    ranges = [[raw["ci95_low"], raw["ci95_high"]]]
    if "larger" in raw:
        ranges.append(raw["larger"])
    published = re.findall(r"\[([^,]+), ([^\]]+)\]", bounds)
    for (lo, hi), values, decision in zip(ranges, published, verdict.split("<br>"), strict=True):
        observed(values[0], lo, metric)
        observed(values[1], hi, metric)
        if metric.startswith("ECE"):
            assert decision == "Descriptive"
        elif lo <= 0 <= hi:
            assert decision == "Unresolved"
        else:
            assert decision == labels[0 if (hi < 0) != high else 1]


def test_published_comparisons_show_correct_values_directions_and_uncertainty():
    """Check all paired tables, including any subsequently published generator results."""
    original = read("_score_audit")["runs"]
    direct = read("_direct")
    body = (ROOT/"README.md").read_text(encoding="utf-8")
    tables = re.findall(r"^\| Metric \|.*?Range favors \|\n(?:\|[^\n]*\n)+", body, re.M)
    seen = set()
    for table in tables:
        head, _, *rows = [[t.strip() for t in s.strip("|").split("|")] for s in table.splitlines()]
        names = head[1:3]
        a, b = [v.split()[0] for v in names]
        has_time = any(r[0].startswith("Time ") for r in rows)
        if a == "M4a":
            assert b == "L-GATr-slim"
            if "pythia" not in seen:
                q = read("qg_followup/comparison")["scores"]
                left, right, ci = q["m4a"], q["slim"], q["paired"]
                name = "pythia"
            else:
                h = read("qg_followup/generator_slim")["scores"]["herwig"]
                left, right, ci = h["m4a"]["values"], h["slim"]["values"], h["paired"]["intervals"]
                name = "herwig"
        elif len(rows) == 5:
            assert (a, b) == ("M2v3", "B2")
            panel = read("_source_overlap")["panels"]["truth"]
            left, right = panel["values"][a], panel["values"][b]
            lo, hi = panel["paired"][b]["ci95"]
            ci = {"nll": {"ci95_low": lo, "ci95_high": hi}}
            name = "truth"
        else:
            sample = "full" if has_time else "filtered"
            left, right = [original[COHORT[k][0]][sample] for k in (a, b)]
            if has_time:
                for key, d in ((a, left), (b, right)):
                    d["elapsed_sec"] = read(COHORT[key][0])["elapsed_sec"]
            ci = direct[sample][a+"-"+b]
            name = sample+"-"+a+"-"+b
        assert name not in seen
        seen.add(name)
        assert len(rows) == len({row[0].split()[0] for row in rows}) == (5 if name == "truth" else 9+has_time)
        assert len(ci) == (1 if name == "truth" else 9)
        for row in rows:
            check_row(row, left, right, ci, names)
    expected = {"full-"+pair for pair in direct["full"]} | {"filtered-M2v3-B2", "truth"}
    if (RESULTS/"qg_followup/comparison.json").exists():
        expected.add("pythia")
    if (RESULTS/"qg_followup/generator_slim.json").exists():
        expected.add("herwig")
    assert expected == seen
