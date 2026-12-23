"""Every published method should be traceable even if a reader sees just one row."""

import json
import re

import pytest

from collider_ml.publication.data import COHORT, DATASETS, PAUSED, ROOT
from collider_ml.publication.tables import interval


def test_signed_paired_intervals_keep_the_signs_of_both_endpoints():
    values = {"estimate": .1, "ci95_low": -.2, "ci95_high": .3}
    assert interval(values, "nll", signed=True) == "+0.100000 [-0.200000, +0.300000]"
    assert interval(values, "nll") == "0.100000 [-0.200000, 0.300000]"


def test_identifiers_in_paths_and_source_labels_survive_rendering():
    from collider_ml.publication.attribution import label, tagged

    source = "[B1](reports/B1/test.json) · M2v3, C1b. `C2`"
    expected = f"[{label('B1')}](reports/B1/test.json) · {label('M2v3')}, {label('C1b')}. `C2`"
    assert tagged(source) == expected
    assert tagged(expected) == expected
    assert set(COHORT) | set(PAUSED) == {k for k in (*COHORT, *PAUSED) if label(k) != k}


@pytest.mark.parametrize("use_ours", [True, False])
def test_direction_depends_on_the_metric_and_the_values(use_ours):
    from collider_ml.publication.attribution import compare

    scores = {"accuracy": .75, "roc_auc": .8, "nll": .13, "r50": 10, "r30": 15}
    baseline = dict(scores, accuracy=.65, nll=.09, r50=12)
    values = compare(scores, baseline) if use_ours else compare(baseline, scores)
    wins, losses = (["Accuracy"], ["NLL", "R50"])
    if not use_ours:
        wins, losses = losses, wins
    assert values == (wins, losses, ["AUC", "R30"])
    with pytest.raises(ValueError):
        compare(scores, dict(baseline, accuracy=float("nan")))


def test_partial_or_mismatched_comparisons_are_rejected():
    from collider_ml.publication.attribution import compare

    with pytest.raises(ValueError):
        compare({"nll": .1}, {"roc_auc": .9})
    with pytest.raises(ValueError):
        compare({"val_temperature": .9}, {"val_temperature": 1.1})


def test_each_local_run_and_reported_external_result_has_a_visible_origin():
    from collider_ml.publication.attribution import CREDIT, label

    text = (ROOT / "README.md").read_text(encoding="utf-8")
    # Keep URL paths, historical identifier in inline code and command examples literal.
    prose = re.sub(r"```.*?```", lambda m: m[0] if m[0].startswith("```mermaid") else "", text, flags=re.S)
    prose = re.sub(r"\]\([^)]+\)|`[^`]+`", "", prose)
    for key in (*COHORT, *PAUSED):
        assert label(key) in prose, key
        remaining = prose.replace(label(key), "")
        assert not re.search(rf"\b{key}\b", remaining), [
            line for line in remaining.splitlines() if re.search(rf"\b{key}\b", line)
        ]
    data = json.loads((ROOT / "site/data.json").read_bytes())
    for r in data["references"]:
        line, = [t for t in text.splitlines() if t.startswith(f"| {DATASETS[r['dataset']]} | `{r['name']}`")
                 and r["arxiv"] in t]
        assert CREDIT[r["name"]] in line and "https://arxiv.org/" in line
        assert label("M2v3" if r["dataset"] == "top" else "M4a") in line


def test_summary_keeps_accuracy_calibration_and_time_tradeoffs_separate():
    from collider_ml.publication.attribution import comparison_table, label

    data = json.loads((ROOT / "site/data.json").read_bytes())
    verdict = comparison_table(data)
    for method in ("M2v3", "M2v2"):
        for baseline in ("B1", "B2", "C2"):
            line = next(s for s in verdict.splitlines() if label(method) in s and label(baseline) in s)
            _, _, win, loss, _ = [s.strip() for s in line.strip("|").split("|")]
            assert "Accuracy" in win and "ECE" in loss and "Time" in loss
            assert ("NLL" in win) == (method == "M2v3" or baseline == "C2")
    if "comparison" not in data["qg"]:
        assert label("M4a") not in verdict
    assert label("C1a") not in verdict and label("C1b") not in verdict



def test_quark_gluon_stages_handle_negative_results_and_partial_transfer():
    """Fixture signs deliberately contradict the model prediction across both simulations."""
    from collider_ml.publication.attribution import (
        SLIM,
        comparison_table,
        label,
        qg_details,
        qg_headline,
    )
    from collider_ml.publication.data import METRICS

    d = json.loads((ROOT / "site/data.json").read_bytes())
    ours = d["runs"]["M4a"]
    q = d["qg"] = {"transfer": None}
    assert SLIM in qg_headline(q) and "pending" in qg_headline(q)
    q["fit"] = {"elapsed_sec": ours["seconds"] / 2, "best_step": 1, "total_steps": 1, "validation_aucs": [.7]}
    assert label("M4a") not in comparison_table(d)
    row = {"estimate": .1, "ci95_low": .05, "ci95_high": .15}
    paired = dict.fromkeys(METRICS, row)
    slim = dict(ours["full"], nll=ours["full"]["nll"] - .1)
    q["comparison"] = {"n": 100, "slim": slim, "m4a": ours["full"], "paired": paired}
    q["comparison"]["classes"] = {k: {"m4a": ours["full"], "slim": slim} for k in ("gluon", "quark")}
    headline = qg_headline(q)
    assert "contradicts" in headline and f"favor {SLIM}" in headline
    assert "Pythia" in comparison_table(d) and "Herwig" not in comparison_table(d)
    q["transfer"] = {
        "herwig": {"n": 100, "m4a": {"values": ours["full"]}},
        "changes": {"m4a": {"intervals": paired}},
    }
    assert label("M4a") in qg_details(q) and "Herwig" not in comparison_table(d)
    q["transfer"]["herwig"].update(slim={"values": slim}, paired={"intervals": paired})
    for key in ("m4a", "slim"):
        model = q["transfer"]["herwig"][key]
        model["class_loss"] = dict.fromkeys(("gluon", "quark"), model["values"]["nll"])
    q["transfer"]["changes"]["paired"] = {"intervals": paired}
    assert len([r for r in comparison_table(d).splitlines() if SLIM in r and "NLL, Time" in r]) == 1
    assert "#### Herwig test" in qg_details(q)
    assert qg_details(q).count(f"| Metric | {label('M4a')} | {SLIM} |") == 2
    assert "+0.100000 [+0.050000, +0.150000]" in qg_headline(q)



def test_explorer_exposes_the_same_origins_and_directions():
    from collider_ml.publication.attribution import CREDIT, ROLES, comparisons

    data = json.loads((ROOT / "site/data.json").read_bytes())
    published = data["attribution"]
    assert published["roles"] == ROLES
    assert published["papers"] == CREDIT
    assert published["directions"] == comparisons(data)
    html = (ROOT / "site/index.html").read_text(encoding="utf-8")
    assert 'id="tradeoffs"' in html


def test_example_legend_clears_the_jet_titles(monkeypatch):
    """Catch overlaps introduced by additional visible method credits in the figure."""
    from collider_ml.publication import figures

    def inspect(fig, name):
        assert name == "sample_jets_comparison"
        fig.canvas.draw()
        credit = next(t for t in fig.texts if "B2" in t.get_text())
        for axis in fig.axes:
            assert not credit.get_window_extent().overlaps(axis._left_title.get_window_extent())
        figures.plt.close(fig)

    monkeypatch.setattr(figures, "save", inspect)
    figures.examples(json.loads((ROOT / "site/data.json").read_bytes()))

def test_compact_tables_retain_method_source_cost_and_every_score():
    """Keep local pairs and paper pairs in view in the narrower repository frame."""
    from collider_ml.publication.attribution import CREDIT
    from collider_ml.publication.tables import literature, number, overview

    d = json.loads((ROOT / "site/data.json").read_bytes())
    ours = overview(d, credit=True).splitlines()
    papers = literature(d, compare_local=True).splitlines()
    assert all(len(line.strip("|").split("|")) == 8 for line in ours + papers)
    for k, item in d["runs"].items():
        row, = [line for line in ours if f"[{k}]" in line]
        assert DATASETS[item["dataset"]] in row and f"{item['params']:,}" in row
        assert item["id"]+".json" in row
        for field in ("accuracy", "roc_auc", "r50", "r30", "nll", "nll_temp_scaled"):
            value = item["full"][field]
            assert (f"{value:.3%}" if field == "accuracy" else number(value, field)) in row
    for line, item in zip(papers[2:], d["references"], strict=True):
        assert CREDIT[item["name"]] in line and item["arxiv"] in line
        assert item["training"] in line and item["size"] in line
        for field in ("accuracy", "roc_auc", "r50", "r30"):
            key = "M2v3" if item["dataset"] == "top" else "M4a"
            assert number(d["runs"][key]["full"][field], field) in line
            assert f"{item[field]:g}" in line
        assert line.count(" vs ") == 4


@pytest.mark.parametrize("gap,winner", [(.10, "L-GATr-slim (prior)"), (-.10, "M4a (ours)"), (0., "Equal")])
def test_both_simulations_put_loss_next_to_the_same_width_baseline(gap, winner):
    """The generator change and a classifier comparison are different estimands."""
    from collider_ml.publication.attribution import qg_headline

    def ci(x):
        return {"estimate": x, "ci95_low": x-.03, "ci95_high": x+.03}

    def sample(b, x):
        return {
            "n": 200,
            "m4a": {"values": {"nll": b+x}}, "slim": {"values": {"nll": b}},
            "paired": {"intervals": {"nll": ci(x)}},
        }

    q = {
        "comparison": {"n": 200, "m4a": {"nll": .6}, "slim": {"nll": .5}, "paired": {"nll": ci(.1)}},
        "transfer": {"pythia": sample(.5, .1), "herwig": sample(.8, gap),
                     "changes": {"m4a": {"intervals": {"nll": ci(.2+gap)}},
                                 "slim": {"intervals": {"nll": ci(.3)}},
                                 "paired": {"intervals": {"nll": ci(gap-.1)}}}},
    }
    text = qg_headline(q)
    assert "| Test jets | M4a (ours) | L-GATr-slim (prior) |" in text
    assert "| Pythia | 0.600000 | **0.500000** |" in text
    rows = [r for r in text.splitlines() if r.startswith("| Herwig |")]
    assert len(rows) == 1 and rows[0].endswith(f"{winner} |")
    assert f"{.8+gap:.6f}" in rows[0] and "0.800000" in rows[0]
    assert f"{gap:+.6f}" in rows[0]
    assert "Left − right" in text and "lower loss" in text.lower()
