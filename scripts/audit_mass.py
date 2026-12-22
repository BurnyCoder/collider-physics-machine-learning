"""Independent check of all reported dependence, mass histogram and window diagnostics.

Run with dcor==0.7 as an optional uv dependency. This script uses no model code.
https://dcor.readthedocs.io/en/latest/functions/dcor.u_distance_stats_sqr.html
https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html
"""

import logging
from pathlib import Path

import dcor
import numpy as np
from scipy.special import expit
from scipy.stats import entropy

from collider_ml.evaluation.evidence import digest
from collider_ml.publication.data import RESULTS, read
from collider_ml.utils import atomic_write_json


def dependence(x, y):
    """Use dcor's U-statistics for each randomized block, then pool and delete one block."""
    order = np.random.default_rng(42).permutation(len(y))[:50_000]
    if order.size != 50_000:
        raise ValueError("Archived mass panels require all 25 blocks")
    blocks = []
    for idx in order.reshape(25, 2_000):
        # The API estimates squared terms. Do not average its correlation field.
        result = dcor.u_distance_stats_sqr(x[idx], y[idx], method="naive")
        blocks.append([result.covariance_xy, result.variance_x, result.variance_y])
    terms = np.asarray(blocks)

    def estimate(used):
        cov, a, b = used.mean(axis=0)
        if a <= 0 or b <= 0:
            return 0.0
        return float(np.sqrt(np.clip(cov / (np.sqrt(a) * np.sqrt(b)), 0, 1)))

    count = len(terms)
    omit = [estimate(np.delete(terms, i, axis=0)) for i in range(count)]
    return estimate(terms), float(np.std(omit) * np.sqrt(count - 1))


def distortion(passing, inclusive, offset):
    """Use the entropy identity for divergence in bits instead of squaring the distance."""
    p = (passing + offset) / (passing + offset).sum()
    q = (inclusive + offset) / (inclusive + offset).sum()
    return float(entropy((p + q) / 2, base=2) - (entropy(p, base=2) + entropy(q, base=2)) / 2)


def rejection(positive, negative, efficiency):
    """Cut at the corresponding signal order statistic and give fractional credit within ties."""
    target = efficiency * len(positive)
    cutoff = np.sort(positive)[-int(np.ceil(target))]
    fraction = (target - np.count_nonzero(positive > cutoff)) / np.count_nonzero(positive == cutoff)
    accepted = np.count_nonzero(negative > cutoff) + fraction * np.count_nonzero(negative == cutoff)
    return float(len(negative) / max(0.5, accepted))


def compare(run, meta, previous):
    """Start from the frozen source rows. Match mass to the permuted feature in C1b."""
    prediction = RESULTS / "frozen" / f"{run}.npz"
    task = meta["dataset"]
    panel = RESULTS / "frozen" / f"{task}.npz"
    if (
        digest(prediction) != meta["sha256"]
        or digest(panel) != read("_split_audit")[task]["panel_sha256"]
    ):
        raise ValueError("Frozen evidence changed")
    with np.load(prediction, allow_pickle=False) as data, np.load(panel, allow_pickle=False) as x:
        y = x["test_y"]
        np.testing.assert_array_equal(y, data["test_targets"])
        z0, z1 = data["test_logits"].astype(float).T
        z = z1 - z0
        mass = x["test_mass"]
    if run != meta["source_checkpoint"]:
        seed = read(run)["config"]["data"]["control_seed"]
        mass = np.random.default_rng(seed).permutation(mass)
    p = expit(z)
    d, se = dependence(p[y == 0], mass[y == 0])
    sig, bkg = y == 1, y == 0
    passed = bkg & (p >= np.median(p[sig]))
    (low, high), limit = ((140, 210), 300) if task == "top" else ((25, 55), 140)
    window = (mass >= low) & (mass <= high)
    edges = np.linspace(0, limit, 21)
    # Construct the counts by bin assignment, including the final right edge.
    def counts(mask):
        m = mass[mask & (mass >= 0) & (mass <= limit)]
        return np.bincount(np.searchsorted(edges[1:-1], m, side="right"), minlength=20)

    after, total = counts(passed), counts(bkg)
    recovered = {
        "qcd_dcorr": d,
        "qcd_dcorr_se": se,
        "qcd_jsd_eps50": distortion(after, total, 1e-12),
        "qcd_pass_count_eps50": int(passed.sum()),
        "mass_window_gev": [low, high],
        "mass_window_n_jets": int(window.sum()),
        "mass_window_r50": rejection(z[window & sig], z[window & bkg], 0.50),
        "mass_window_r30": rejection(z[window & sig], z[window & bkg], 0.30),
    }
    reference = previous[run]["mass"]
    if set(reference) != set(recovered):
        raise ValueError("Unexpected archived measurement set")
    errors = {}
    for key, value in recovered.items():
        errors[key] = float(np.max(np.abs(np.asarray(reference[key]) - value)))
        np.testing.assert_allclose(value, reference[key], atol=1e-9, rtol=0, err_msg=f"{run}.{key}")
    return {
        "reconstructed": recovered,
        "absolute_errors": errors,
        "inclusive_outside_bins": int(bkg.sum() - total.sum()),
        "passing_outside_bins": int(passed.sum() - after.sum()),
        "realized_signal_efficiency": float(np.mean(p[sig] >= np.median(p[sig]))),
        "jsd_no_pseudocount": distortion(after, total, 0),
    }


def main():
    """Publish only after all panels and both assignments of M2v2 pass."""
    logging.basicConfig(format="%(asctime)s | %(message)s", level=logging.INFO)
    previous = read("_score_audit")["runs"]
    records = {}
    for name, metadata in read("frozen/manifest").items():
        records[name] = compare(name, metadata, previous)
        logging.info("Reproduced mass diagnostics for %s", name)
    atomic_write_json(Path(RESULTS / "_mass_crosscheck.json"), {"dcor": dcor.__version__, "runs": records})


if __name__ == "__main__":
    main()
