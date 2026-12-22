"""Fixed precision study, with no tagger, test selection or parameter changes.

Run with optional statsmodels for the independent paired-power check.
The historical data and intervals remain intact. See reports/reviews/precision-plan.md.
"""

import argparse
import csv
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import __version__ as scipy_version

from collider_ml.evaluation.evidence import binary_scores, digest
from collider_ml.evaluation.precision import TailScores, endpoint_mc, required_shift, sample_block
from collider_ml.publication.data import COHORT, RESULTS, read

MODELS = ("M2v3", "B2", "B1", "M2v2")
METRICS = ("r50", "r30")
BLOCKS, LENGTH, SEED = 50, 2000, 20261222
PANELS = ("full", "filtered")


def scores_for(panel):
    """Match prediction order and reproduce each point estimate before sampling."""
    split, values = read("_split_audit")["top"], read("_score_audit")["runs"]
    manifest = read("frozen/manifest")

    def get(name, sha):
        path = RESULTS / "frozen" / f"{name}.npz"
        if digest(path) != sha:
            raise ValueError(f"{name} archive changed")
        with np.load(path, allow_pickle=False) as data:
            return dict(data)

    x = get("top", split["panel_sha256"])
    keep = x["test_keep"] if panel == "filtered" else slice(None)
    y = x["test_y"][keep]
    scores = []
    for model in MODELS:
        run = COHORT[model][0]
        raw = get(run, manifest[run]["sha256"])
        np.testing.assert_array_equal(raw["test_targets"], x["test_y"])
        z = binary_scores(raw["test_logits"])[keep]
        score = TailScores(z[y == 1], z[y == 0])
        point = score.rejections(np.ones(len(score.a)), np.ones(len(score.b)))
        np.testing.assert_allclose(
            point, [values[run][panel][k] for k in METRICS], rtol=0, atol=1e-9
        )
        scores.append(score)
    return scores


def simulate(panel, stream, workers):
    """Spawn separate streams per block, always collect in the same order."""
    scores = scores_for(panel)

    def simulate_one(seed):
        result = sample_block(scores, LENGTH, seed)
        logging.info("Finished %s block %s", panel, seed.spawn_key)
        return result

    # https://numpy.org/doc/stable/reference/random/parallel.html
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return np.stack(list(pool.map(simulate_one, stream.spawn(BLOCKS))))


def summarize(samples):
    """All quantiles use the frozen historical NumPy linear interpolation convention."""
    flat = samples.ravel()
    quantiles = [0.025, 0.975]
    intervals = np.quantile(samples, quantiles, axis=1, method="linear").T
    return {
        "pooled": np.quantile(flat, quantiles, method="linear").tolist(),
        "mc": [endpoint_mc(flat, p) for p in quantiles],
        "lower_positive": int((intervals[:, 0] > 0).sum()),
        "blocks": intervals.tolist(),
    }


def design():
    """Compare exact two-tailed power with an independently implemented t-test calculation."""
    import statsmodels
    from scipy.stats import norm
    from statsmodels.stats.power import TTestPower

    with (RESULTS / "_power_reference.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    reference = {(int(r["pairs"]), int(r["divisor"])): float(r["required"]) for r in rows}
    samples = []
    for n in (3, 5):
        for size in (1, 6):
            alpha = 0.05 / size
            delta = required_shift(n, alpha)
            check = float(TTestPower().power(delta, n, alpha, alternative="two-sided"))
            # The negative tail can return NaN at large noncentrality. Record that explicitly.
            # T < -c requires the normal numerator to be negative. Thus its probability
            # is at most Phi(-delta*sqrt(n)), separately checked against a two-tailed R solution.
            upper = float(TTestPower().power(delta, n, alpha / 2, alternative="larger"))
            bound = float(norm.cdf(-delta * np.sqrt(n)))
            error = abs(check - 0.8) if np.isfinite(check) else abs(upper - 0.8) + bound
            r_delta = reference[n, size]
            if not (error < 1e-6 and abs(r_delta - delta) < 1e-8):
                raise ValueError(f"Unresolved power discrepancy for {n} pairs, alpha {alpha}, {check}")
            samples.append({
                "pairs": n, "divisor": size, "alpha": alpha, "target": 0.8, "required": delta,
                "reference_power": check if np.isfinite(check) else None,
                "right_tail": upper, "left_bound": bound, "r_shift": r_delta,
                "minimum_sign_p": 2 / (2**n),
            })
    return {"statsmodels": statsmodels.__version__, "checks": samples, "R": rows[0]["R"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    logging.basicConfig(format="%(asctime)s | %(message)s", level=logging.INFO)
    result = {
        "power": design(), "seed": SEED, "blocks": BLOCKS, "length": LENGTH,
        "numpy": np.__version__, "scipy": scipy_version, "models": MODELS,
        "metrics": METRICS, "panels": {},
    }
    logging.info("Verified paired design calculations. Starting fixed simulation.")
    streams = np.random.SeedSequence(SEED).spawn(len(PANELS))
    archive = {}
    for panel, stream in zip(PANELS, streams, strict=True):
        draws = simulate(panel, stream, args.workers)
        archive[panel] = draws
        result["panels"][panel] = {
            model: {k: summarize(draws[:, :, i, j]) for j, k in enumerate(METRICS)}
            for i, model in enumerate(MODELS[1:])
        }
    # Defer the common utility's torch import until the full CPU calculation completes.
    from collider_ml.utils import atomic_write_json

    args.out.mkdir(parents=True, exist_ok=True)
    file = args.out / "_precision_draws.npz"
    tmp = file.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **archive)
    tmp.replace(file)
    result["draws_sha256"] = digest(file)
    atomic_write_json(args.out / "_precision.json", result)
    logging.info("All panels saved to %s", args.out)


if __name__ == "__main__":
    main()
