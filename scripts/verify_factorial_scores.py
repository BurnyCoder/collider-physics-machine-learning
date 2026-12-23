"""Reproduce the early Top measurements using the released logits and a saturated model.

Run after regeneration. This check is independent of the fitting and publication modules.
Use scripts/verify_factorial_sign.R for exact tests on the complete matrix.
"""

import json
import logging
from math import hypot
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.special import log_softmax
from scipy.stats import sem

if __package__:
    from .verify_qg_scores import compare, odds, score
else:
    from verify_qg_scores import compare, odds, score

ROOT = Path(__file__).resolve().parents[1] / "results"
EARLY = ROOT / "early_top"


def effects(block):
    """Solve L = a + b*x + c*y + d*x*y on the four observed corners, jet by jet.

    https://www.itl.nist.gov/div898/handbook/pri/section3/pri3331.htm
    https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html
    """
    if set(block) != {"11", "00", "01", "10"}:
        raise ValueError("A complete block is required")
    x, y = 2*np.array([list(code) for code in block], dtype=float).T - 1
    model = np.column_stack((np.ones_like(x), x, y, x*y))
    _, b, c, d = np.linalg.solve(model, np.stack(list(block.values())))
    # A full change from -1 to +1 spans two coded units. The registered
    # interaction spans two units on each axis, hence four times d.
    return {
        "C": 2*b, "P": 2*c, "CP": 4*d, "C0": 2*(b-d), "C1": 2*(b+d),
        "P0": 2*(c-d), "P1": 2*(c+d), "joint": 2*(b+c),
    }


def verify_contrasts(blocks, y, report):
    """Cross-check means, seed dispersion and the stratified conditional jet intervals."""
    n = len(blocks)
    if n != report["complete_blocks"] or (report["tests"] is not None) != (n == 8):
        raise ValueError("Wrong block count or test availability")
    solved = [effects(block) for block in blocks]
    saved = report["contrasts"]
    if saved.keys() != (solved[0].keys() if n else set()):
        raise ValueError("Missing or additional contrast")
    for k, item in saved.items():
        panel = np.stack([r[k] for r in solved])
        values = panel.mean(axis=1)
        compare(values, item["values"])
        compare([values.mean(), np.median(values)], [item["mean"], item["median"]])
        if n > 1:
            compare(values.std(ddof=1), item["sd"])
        elif item["sd"] is not None:
            raise ValueError("One seed cannot estimate dispersion")
        if n != 8 or k not in ("C", "P", "CP"):
            if "jet" in item:
                raise ValueError("Unexpected interval")
            continue
        # A jet repeated across seeds contributes one averaged observation.
        # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.sem.html
        avg = panel.mean(axis=0)
        se = hypot(*(sem(avg[y == j])*np.mean(y == j) for j in (0, 1)))
        half = se * NormalDist().inv_cdf(.975)
        row = item["jet"]
        compare([avg.mean(), se, avg.mean()-half, avg.mean()+half],
                [row["estimate"], row["se"], *row["ci95"]])


def verify():
    """Check all reported scores and include only fully observed seeds in the contrasts."""
    with np.load(EARLY/"inputs.npz", allow_pickle=False) as rows:
        ids = rows["panel"]
    with np.load(ROOT/"controls/inputs.npz", allow_pickle=False) as known:
        y = known["val"][ids].astype(int)
    with np.load(EARLY/"truth.npz", allow_pickle=False) as truth:
        keep = truth["keep"]
    cells = sorted(EARLY.glob("cell-*.json"))
    if not cells:
        raise ValueError("No frozen cells")
    summary = json.loads((EARLY/"analysis.json").read_bytes())
    extra = json.loads((EARLY/"truth_sensitivity.json").read_bytes())
    subset = {(r["seed"], r["arm"]): r for r in extra["cells"]}
    if len(cells) != len(subset):
        raise ValueError("Missing retained subset measurements")
    by_seed = {}
    for file in cells:
        r = json.loads(file.read_bytes())
        cfg = r["config"]
        arm = "".join(str(cfg["factorial"][k]) for k in ("coupling", "pair"))
        with np.load(file.with_suffix(".npz"), allow_pickle=False) as data:
            np.testing.assert_array_equal(data["indices"], ids)
            np.testing.assert_array_equal(data["targets"], y)
            logits = data["logits"].astype(float)
        # Compare both logit columns directly, independent of the binary log-add-exp form.
        # https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_softmax.html
        losses = -log_softmax(logits, axis=1)[np.arange(len(y)), y]
        measured = score(y, odds(logits), 1.)
        for key in ("accuracy", "roc_auc", "r30", "r50", "ece_raw", "nll"):
            compare(measured[key], r["values"][key])
        other = subset.pop((cfg["seed"], arm))
        compare([losses.mean(), losses[keep].mean()], [other["full"], other["retained"]])
        by_seed.setdefault(cfg["seed"], {})[arm] = losses
    blocks = [b for b in by_seed.values() if len(b) == 4]
    verify_contrasts(blocks, y, summary)
    retained = [effects({k: v[keep] for k, v in block.items()}) for block in blocks]
    if blocks:
        for k in ("C", "P", "CP", "joint"):
            sub = extra["contrasts"][k]
            compare([s[k].mean() for s in retained], sub["retained"])
            compare(summary["contrasts"][k]["values"], sub["full"])
    logging.info("Verified %d fits on both panels and %d complete seed blocks", len(cells), len(blocks))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    verify()
