"""Post hoc paired comparisons on two frozen Top panels.

Design, caveats and references are in reports/reviews/direct-comparisons-plan.md.
The smaller and larger simulations stay distinct. The latter saved only contrasts.
"""

import logging

import numpy as np

from collider_ml.publication.data import COHORT, METRICS, RESULTS, read

from .control_records import check_numbers, load_arrays
from .evidence import binary_scores, bootstrap, digest, independent_metrics, interval

CANDIDATES = ("M2v3", "M2v2")
BASELINES = ("B2", "B1", "C2")
PANELS = ("full", "filtered")
FIELDS = (*METRICS, "brier", "ece_raw", "ece_temp_scaled")
SIZE, SEED = 2000, 42
ARCHIVE = RESULTS / "_direct_draws.npz"


def contrasts(points, draws, left, right):
    """Subtract within each draw. Marginal bounds cannot be subtracted."""
    return {
        k: interval(points[left][k] - points[right][k], values - draws[right][k])
        for k, values in draws[left].items()
    }


def verify_draws(draws, points, keys, size, known):
    """Enforce exact membership and reproduce all previously archived paired summaries."""
    if set(draws) != set(points):
        raise ValueError("Missing or unexpected models")
    for record in draws.values():
        if set(record) != set(keys) or any(
            x.shape != (size,) or not np.isfinite(x).all() for x in record.values()
        ):
            raise ValueError("Invalid measures or draws")
    for (a, b), expected in known.items():
        check_numbers(expected, contrasts(points, draws, a, b))


def larger(values, left, right, key):
    """Recover M2v2−B from (M2v3−B)−(M2v3−M2v2) on every common bootstrap draw."""
    if left not in CANDIDATES or key not in ("r50", "r30") or right == left:
        raise ValueError("Invalid rejection contrast")
    if right == "C2":
        return None
    cols = ("B2", "B1", "M2v2")
    y = values[..., ("r50", "r30").index(key)]
    result = y[..., cols.index(right)]
    if left == "M2v2":
        result = result - y[..., cols.index(left)]
    return result.ravel()


def sources():
    """Bind all test predictions to one panel, including the control architecture."""
    manifest, panel = read("frozen/manifest"), read("_split_audit")["top"]["panel_sha256"]
    x = load_arrays(RESULTS / "frozen/top.npz", panel)
    z, hashes = {}, {"top": panel}
    ids = set()
    for key in (*CANDIDATES, *BASELINES):
        run = COHORT[key][0]
        record = manifest[run]
        if record["dataset"] != "top":
            raise ValueError("Only Top models can be compared on these rows")
        ids.add(record["test_panel_sha256"])
        hashes[key] = record["sha256"]
        raw = load_arrays(RESULTS / "frozen" / (run+".npz"), hashes[key])
        np.testing.assert_array_equal(raw["test_targets"], x["test_y"])
        z[key] = binary_scores(raw["test_logits"])
    if len(ids) != 1 or len(ids.pop()) != 64 or x["test_keep"].dtype != bool:
        raise ValueError("Different input order or invalid exclusion mask")
    return x, z, hashes


def simulate():
    """Class-stratified sampling, sharing the index stream across all five scores per panel."""
    x, logits, _ = sources()
    saved = read("_score_audit")["runs"]
    arrays = {}
    for panel in PANELS:
        mask = x["test_keep"] if panel == "filtered" else slice(None)
        y = x["test_y"][mask]
        for key, z in logits.items():
            ref = saved[COHORT[key][0]]
            t = ref[panel]["val_temperature"]
            if ref[panel+"_n"] != len(y) or ref["replicates"] != SIZE:
                raise ValueError("Mismatch in observation or replicate count")
            check_numbers(independent_metrics(y, z[mask], t), ref[panel])
            logging.info("Resampling %s on %s (%d jets)", key, panel, len(y))
            record = bootstrap(y, z[mask], t, SIZE, SEED, calibration=True)
            arrays[f"{panel}_{key}"] = np.stack([record[k] for k in FIELDS])
    return arrays


def summarize(archive):
    """Rebuild the entire paired report, including small-sample uncertainty in ECE."""
    from collider_ml.publication.precision import verified_precision

    precision = verified_precision()
    primary = read("_score_audit")
    x, logits, hashes = sources()
    ids = {k: COHORT[k][0] for k in logits}
    known = primary["pairs"]
    wide = load_arrays(RESULTS / "_precision_draws.npz", precision["draws_sha256"])
    if set(archive) != {f"{panel}_{k}" for panel in PANELS for k in ids}:
        raise ValueError("Missing or unexpected score array")
    result = {"fields": list(FIELDS), "seed": SEED, "repeats": SIZE, "inputs": hashes,
              "larger_draws_sha256": precision["draws_sha256"], "larger_size": precision["length"]*precision["blocks"]}
    for panel in PANELS:
        mask = x["test_keep"] if panel == "filtered" else slice(None)
        y = x["test_y"][mask]
        points = {k: primary["runs"][v][panel] for k, v in ids.items()}
        draws = {k: dict(zip(FIELDS, archive[f"{panel}_{k}"], strict=True)) for k in ids}
        verify_draws(draws, points, FIELDS, SIZE, {
            ("M2v3", k): known[ids[k]][panel] for k in ("B2", "B1", "M2v2")
        })
        for k, record in draws.items():
            # Check every available marginal plus draw alignment for the additional measures.
            original = primary["runs"][ids[k]].get(panel+"_intervals") or {}
            check_numbers(original, {m: interval(points[k][m], a) for m, a in record.items()})
            t = points[k]["val_temperature"]
            first = bootstrap(y, logits[k][mask], t, 2, SEED, calibration=True)
            check_numbers(first, {m: a[:2] for m, a in record.items()})
        pairs = {}
        for a in CANDIDATES:
            for b in (*BASELINES, "M2v2"):
                if b == a:
                    continue
                rows = contrasts(points, draws, a, b)
                for k in ("r50", "r30"):
                    values = larger(wide[panel], a, b, k)
                    if values is not None:
                        rows[k]["larger"] = np.quantile(values, [.025, .975]).tolist()
                pairs[f"{a}-{b}"] = rows
        result[panel] = pairs
    return result


def verified():
    """Use the archived draws only after checking digests, membership and every interval."""
    r = read("_direct")
    arrays = load_arrays(ARCHIVE, r["draws_sha256"])
    actual = summarize(arrays)
    for k in PANELS:
        check_numbers(actual[k], r[k])
        check_numbers(r[k], actual[k])
        actual[k] = r[k]
    if {**actual, "draws_sha256": digest(ARCHIVE)} != r:
        raise ValueError("Unexpected direct comparison inputs")
    return r
