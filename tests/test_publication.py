"""Prevent the most consequential reporting errors from recurring."""

import json
import re
from pathlib import Path

import pytest

from collider_ml.publication.data import ROOT, block, update


def test_sources_and_permutation(study):
    data = study
    main = data["runs"]["M2v3"]
    perm = data["runs"]["C1b"]
    assert main["dataset"] == "top" and main["seed"] == 42
    assert perm["mass"]["qcd_dcorr"] > 0.8
    assert perm["train_excluded"]["roc_auc"] == pytest.approx(0.49866022)
    assert perm["weights"] is None
    assert data["runs"]["M4a"]["train_excluded"] == data["runs"]["M4a"]["full"]
    assert main["full"]["roc_auc"] - data["runs"]["B2"]["full"]["roc_auc"] == pytest.approx(
        data["pairs"]["B2"]["full"]["roc_auc"]["estimate"]
    )
    assert data["pairs"]["B2"]["full"]["r50"]["ci95_low"] <= 0
    assert len(data["references"]) >= 16


def test_missing_or_repeated_delimiters_fail_closed(tmp_path: Path):
    path = tmp_path / "paper.md"
    path.write_text("before\n" + block("scores", "old") + "\nafter", encoding="utf-8")
    update(path, {"scores": "new"})
    assert path.read_text(encoding="utf-8") == "before\n" + block("scores", "new") + "\nafter\n"
    with pytest.raises(ValueError):
        update(path, {"invisible": "oops"})
    path.write_text(path.read_text(encoding="utf-8") * 2, encoding="utf-8")
    with pytest.raises(ValueError):
        update(path, {"scores": "duplicated"})


def test_same_numbers_reach_readers(study):
    data = study
    rendered = json.loads((ROOT / "site/data.json").read_bytes())
    assert rendered == data
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for path in (ROOT / "assets/figures").glob("*.png"):
        assert f"(assets/figures/{path.name})" in text
    assert "0.574311" in text and "0.498575" in text
    assert "falsified in Stage-1" not in text
    for name in data["runs"]:
        row = data["runs"][name]
        assert f"{row['full']['roc_auc']:.6f}" in text
        report = ROOT / "reports/experiments" / row["id"] / "experiment.md"
        assert f"{row['full']['roc_auc']:.6f}" in report.read_text(encoding="utf-8")


def test_source_scope_figures_and_manuscript(study):
    """Keep the original reader-facing figure set and verify the paper's score rows."""
    data = study
    files = json.loads((ROOT / "results/_review_scope.json").read_bytes())["paths"]
    for path in files:
        if path.startswith("assets/figures/"):
            assert (ROOT / path).is_file()
    for figure in (ROOT / "paper/figures").glob("*.png"):
        assert figure.read_bytes() == (ROOT / "assets/figures" / figure.name).read_bytes()
    for k, r in data["runs"].items():
        name = "qg" if k == "M4a" else "main"
        body = (ROOT / f"paper/generated/table_{name}.tex").read_text(encoding="utf-8")
        line = next(row for row in body.splitlines() if r["id"] in row)
        assert f"{r['full']['roc_auc']:.6f}" in line and f"{r['full']['nll']:.6f}" in line
    pair = data["pairs"]["B2"]["full"]["nll"]
    assert f"{pair['estimate']:+.6f}" in (ROOT / "paper/generated/table_paired.tex").read_text()


def test_explorer_reads_measures_instead_of_embedded_results(study):
    """Prevent copied numbers from drifting when the evidence is updated."""
    folder = ROOT / "site"
    html = (folder / "index.html").read_text(encoding="utf-8")
    js = (folder / "explorer.js").read_text(encoding="utf-8")
    assert 'fetch($("rawResults").href' in js and 'src="explorer.js?v=' in html
    for r in study["runs"].values():
        assert f"{r['full']['roc_auc']:.5f}" not in html + js
    for field in ("filtered", "ci95_low", "ci95_high", "estimate", "val_roc_auc", "rel_logit_err_max"):
        assert field in js


def test_explorer_cache_follows_each_release(tmp_path):
    """A returning browser should receive the presentation and numbers together."""
    from collider_ml.publication.data import publish_site

    for name in ("index.html", "style.css", "explorer.js"):
        (tmp_path / name).write_bytes((ROOT / "site" / name).read_bytes())

    def token(n):
        publish_site({"n": n}, tmp_path)
        html = (tmp_path / "index.html").read_text(encoding="utf-8")
        versions = re.findall(r'(?:data\.json|style\.css|explorer\.js)\?v=([a-f0-9]+)"', html)
        assert len(versions) == 3 and len(set(versions)) == 1
        assert json.loads((tmp_path / "data.json").read_bytes()) == {"n": n}
        return versions[0]

    first = token(1)
    assert token(1) == first
    second = token(2)
    assert second != first
    (tmp_path / "explorer.js").write_bytes(b"// update\n")
    assert token(2) not in (first, second)
    (tmp_path / "index.html").write_bytes(b'<a href="data.json">Link only</a>')
    with pytest.raises(ValueError, match="asset"):
        token(3)


def test_interrupted_prefix_remains_visible_without_counting_a_second_fit(study):
    """The observation survives changes in status from pending to frozen and assessed."""
    from collider_ml.publication.data import ROOT, read
    from collider_ml.publication.qg_reports import recovery_note

    qg = study["qg"]
    old = read("qg_followup/precheckpoint")["interrupted_history"]
    assert qg["recovery"]["rows"] == len(old)
    assert qg["recovery"]["last"] == old[-1]["step"]
    for path in ("reports/reviews/qg-precheckpoint.md", "reports/reviews/qg-comparison.md",
                 "reports/runs.md", "reports/progress.md"):
        assert recovery_note(qg) in (ROOT/path).read_text(encoding="utf-8")


def test_qg_claims_follow_the_evidence_stages(study):
    """Selection, the fitted-model contrast and transport each need different evidence."""
    qg = study["qg"]
    documents = [ROOT / path for path in (
        "README.md", "reports/summary.md", "reports/reviews/qg-comparison.md",
        "paper/generated/input_diagnostics.tex",
    )]
    run = "qg_slim_followup_s42"
    card = ROOT / f"reports/model-cards/{run}.md"
    assert card.exists() == ("fit" in qg)
    if "fit" not in qg:
        assert not qg["stages"]
        return
    documents.extend([card, ROOT / f"reports/experiments/{run}/experiment.md"])
    text = [p.read_text(encoding="utf-8") for p in documents]
    highest = f"{max(qg['fit']['validation_aucs']):.6f}"
    assert highest in text[3] and highest in text[4]
    if "comparison" not in qg:
        assert qg["stages"] == ["fit"]
        return
    effects = [qg["comparison"]["paired"]["nll"]]
    if qg["transfer"]:
        effects.append(qg["transfer"]["changes"]["m4a"]["intervals"]["nll"])
    for row in effects:
        for field in ("estimate", "ci95_low", "ci95_high"):
            for path, body in zip(documents, text, strict=True):
                assert f"{row[field]:+.6f}" in body, (path, field)
