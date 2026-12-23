"""Loss contrasts at fixed early training, with seeds and common jets kept separate."""

import numpy as np
from scipy.stats import binomtest

from .ablation import paired_loss
from .evidence import binary_scores
from .factorial import CODES, SEEDS
from .metrics import holm_bonferroni

PRIMARY = ("C", "P", "CP")


def losses(labels, logits):
    """Stable per-jet negative log likelihood for binary logits on the Top task."""
    if (
        labels.ndim != 1 or logits.shape != (len(labels), 2)
        or set(np.unique(labels)) != {0, 1} or not np.isfinite(logits).all()
    ):
        raise ValueError("Expected matched binary labels and logits")
    z = binary_scores(logits)
    return np.logaddexp(0., np.where(labels == 1, -z, z))


def contrasts(values):
    """Average two simple effects per factor. CP is the full difference of differences.

    https://www.itl.nist.gov/div898/handbook/pri/section3/pri3331.htm
    """
    if set(values) != set(CODES):
        raise ValueError("The four factorial arms must be present in a block")
    both, neither, only_c, only_p = (np.asarray(values[k], dtype=np.float64) for k in CODES)
    if any(v.shape != both.shape or not np.isfinite(v).all() for v in (both, neither, only_c, only_p)):
        raise ValueError("Incompatible loss values")
    c0, c1 = only_c-neither, both-only_p
    p0, p1 = only_p-neither, both-only_c
    return {
        "C": (c0+c1)/2., "P": (p0+p1)/2., "CP": c1-c0,
        "C0": c0, "C1": c1, "P0": p0, "P1": p1, "joint": both-neither,
    }


def inference(effects):
    """Test signs over complete seed blocks. A sign probability is distinct from a mean.

    https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/signtest.htm
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html
    """
    if set(effects) != set(PRIMARY):
        raise ValueError("Predeclared family of three tests required")
    tests, raw = {}, {}
    for key in PRIMARY:
        x = np.asarray(effects[key], dtype=np.float64)
        if x.shape != (len(SEEDS),) or not np.isfinite(x).all():
            raise ValueError("Tests require all eight seed blocks")
        k, n = int((x < 0).sum()), int((x != 0).sum())
        ci = None
        if n:
            trial = binomtest(k, n, p=.5, alternative="two-sided")
            raw[key] = float(trial.pvalue)
            ci = list(map(float, trial.proportion_ci(confidence_level=.95, method="exact")))
        else:
            raw[key] = 1.
        tests[key] = {
            "negative": k, "positive": n-k, "ties": len(x)-n, "nonzero": n,
            "probability_ci": ci, "direction": None,
            "contradicts": bool(x.mean() >= 0) if key != "CP" else None,
        }
    # The complete family, including degenerate contrasts, determines every adjustment.
    for key, result in holm_bonferroni(raw, alpha=.05).items():
        tests[key].update(result)
        item = tests[key]
        if result["reject_null"]:
            majority = np.sign(item["positive"]-item["negative"])
            if majority and majority == np.sign(np.mean(effects[key])):
                item["direction"] = "positive" if majority > 0 else "negative"
    return tests


def aggregate(labels, blocks):
    """Each block has four loss vectors on exactly the same validation indices."""
    n = len(blocks)
    if n > len(SEEDS) or labels.ndim != 1 or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Wrong set of seed blocks or validation labels")
    report = {"complete_blocks": n, "contrasts": {}, "tests": None}
    if not n:
        return report
    estimates, per_jet = [], []
    for block in blocks:
        if any(np.shape(v) != labels.shape or np.min(v) < 0 for v in block.values()):
            raise ValueError("Loss vectors must share the same panel and be nonnegative")
        per_jet.append(contrasts(block))
        estimates.append(contrasts({key: np.mean(x, dtype=np.float64) for key, x in block.items()}))
    for key in estimates[0]:
        x = np.array([row[key] for row in estimates])
        record = {
            "values": x.tolist(), "mean": float(x.mean()), "median": float(np.median(x)),
            "sd": float(x.std(ddof=1)) if n >= 2 else None,
        }
        if n == len(SEEDS) and key in PRIMARY:
            # One contrast per jet, averaged over fits, before estimating jet variability.
            average = np.mean([row[key] for row in per_jet], axis=0)
            record["jet"] = paired_loss(average, labels)
            if abs(record["mean"]-record["jet"]["estimate"]) > 1e-12:
                raise ValueError("Per-seed and per-jet averages disagree")
        report["contrasts"][key] = record
    if n == len(SEEDS):
        report["tests"] = inference({k: report["contrasts"][k]["values"] for k in PRIMARY})
    return report
