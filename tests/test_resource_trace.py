"""Independent process samples must retain their units, scope and observation times."""

import json
from datetime import UTC, datetime, timedelta

import pytest


def examples():
    """An idle window is a measurement too. The final window is further apart."""
    start = datetime(2026, 12, 22, tzinfo=UTC)
    return [
        {
            "utc": (start + timedelta(seconds=t)).isoformat(),
            "elapsed": t, "logical_cpus": 8, "host_cpu": p, "process_cpu": p/4,
            "host_ram_bytes": 17 * 2**30, "rss_bytes": 2**30,
            "gpu": p, "used_bytes": (1 + p/25) * 2**30,
        }
        for t, p in ((2, 0), (4, 25), (12, 50))
    ]


def test_observer_attaches_to_the_interpreter_running_the_script(monkeypatch, tmp_path):
    """On Windows the venv redirector can remain alive for the entire worker lifetime."""
    from scripts import sample_resources

    script = tmp_path / "short worker.py"
    proof = tmp_path / "identity.txt"
    script.write_text(
        "import os, sys, pathlib, time\n"
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\n"
        "time.sleep(0.5)\n"
        "sys.exit(7)\n"
    )
    seen = []
    monkeypatch.setattr(sample_resources, "observe", lambda pid, out: seen.append(pid))
    assert sample_resources.run(tmp_path/"samples", [str(script), str(proof)]) == 7
    assert seen == [int(proof.read_text())]


def test_observation_notes_do_not_claim_startup_or_exclusive_inference():
    from collider_ml.publication.resource_report import context

    r = dict(through=10, steps=20, logged={"median": 25, "count": 6},
             regular={"gpu": {"median": 81}, "count": 77}, traces={})
    assert "partway" not in context({"resources": r})
    r["traces"]["qg-eval"] = {}
    note = context({"resources": r})
    assert "partway through validation" in note
    assert "assessment" in note and "bootstrap" in note


def test_regular_samples_are_unweighted_with_reported_gaps():
    from collider_ml.publication.resources import summarize

    d = summarize(examples())
    assert (d["count"], d["span"], d["max_gap"], d["cpus"]) == (3, 10, 8, 8)
    assert d["gpu"] == {"mean": 25, "max": 50, "median": 25}
    assert d["process_cpu"]["mean"] == 6.25
    assert d["rss_gib"]["mean"] == 1
    assert d["host_ram_gib"]["max"] == 17
    assert d["used_gib"]["max"] == 3
    assert d["start"].endswith("02+00:00") and d["end"].endswith("12+00:00")


@pytest.mark.parametrize(("key", "invalid"), [
    ("command", "must not leave the host"), ("host_cpu", None), ("host_cpu", 105),
    ("logical_cpus", 1), ("logical_cpus", 0), ("gpu", float("nan")), ("gpu", -1),
    ("process_cpu", float("inf")), ("used_bytes", 0), ("rss_bytes", -1),
    ("utc", "2026-12-22T00:00:01+00:00"), ("utc", "2026-12-22T00:00:04"),
    ("elapsed", 2), ("elapsed", 3.9e8), ("host_ram_bytes", True),
])
def test_unexpected_columns_values_or_clock_changes_are_rejected(key, invalid):
    from collider_ml.publication.resources import summarize

    rows = examples()
    rows[1][key] = invalid
    with pytest.raises(ValueError):
        summarize(rows)


def test_archive_rejects_replacement_and_tampering(tmp_path):
    from collider_ml.publication.resources import archive, read_trace, summarize

    rows = examples()
    source = tmp_path / "input.jsonl"
    source.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
    target = tmp_path / "qg-fit.json.gz"
    archive(source, target)
    assert read_trace(target) == rows
    with pytest.raises(FileExistsError):
        archive(source, target)
    with pytest.raises(ValueError):
        summarize([])
    source.write_bytes(source.read_bytes() + b'{"missing":')
    with pytest.raises(ValueError):
        archive(source, tmp_path / "qg-eval.json.gz")
    target.write_bytes(target.read_bytes()[:20])
    with pytest.raises((EOFError, OSError, ValueError)):
        read_trace(target)


def test_progress_slices_use_time_cut_not_successful_update_selection(tmp_path):
    from collider_ml.publication.resources import archive, read_trace

    rows = examples()
    source = tmp_path / "input.jsonl"
    source.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
    a, b = tmp_path / "qg-start.json.gz", tmp_path / "qg-rest.json.gz"
    archive(source, a, through=rows[1]["utc"])
    archive(source, b, after=rows[1]["utc"])
    assert read_trace(a) == rows[:2]
    assert read_trace(a) + read_trace(b) == rows
    with pytest.raises(ValueError):
        archive(source, tmp_path / "empty.json.gz", after=rows[-1]["utc"])

def test_fixed_prefix_ends_with_the_validation_and_never_uses_future_rows():
    from collider_ml.publication.resources import through_validation

    rows = [
        {"step": 1, "loss_total": 2}, {"step": 5, "loss_total": 1},
        {"step": 5, "val_roc_auc": .75}, {"step": 10, "loss_total": .3},
        {"step": 10, "val_roc_auc": .9},
    ]
    assert through_validation(rows, 5) == rows[:3]
    for bad in (rows[:2], rows + rows, [rows[3], *rows]):
        with pytest.raises(ValueError):
            through_validation(bad, 5)


def test_partial_or_mismatched_qg_observations_cannot_be_combined():
    from collider_ml.publication.resources import combine

    items = {"qg-start": examples()[:2], "qg-rest": examples()[2:]}
    a = combine(items)
    assert a["qg-fit"]["count"] == 3 and list(a) == ["qg-fit"]
    assert combine({"qg-start": examples()[:2]})["qg-start"]["count"] == 2
    for bad in ({"qg-rest": examples()}, dict(items, **{"qg-rest": examples()})):
        with pytest.raises(ValueError):
            combine(bad)
