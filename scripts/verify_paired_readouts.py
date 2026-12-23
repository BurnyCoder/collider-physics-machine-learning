"""Independent SciPy verification of every published paired readout interval."""

import logging

import numpy as np
from scipy.stats import bootstrap
from sklearn.metrics import r2_score

from collider_ml.evaluation.control_records import load_arrays
from collider_ml.publication.data import RESULTS, read


def difference(y, a, b, axis):
    """The difference of R² on a common target shares the same total sum of squares."""
    denom = np.sum((y-y.mean(axis=axis, keepdims=True))**2, axis=axis)
    return np.sum((y-b)**2 - (y-a)**2, axis=axis) / denom


def verify(task, record, predictions):
    """Index the actual repeated rows using SciPy instead of accumulating multiplicities.

    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
    """
    folder = RESULTS/"probes"
    obs = load_arrays(folder/"observables.npz", record["inputs"]["observables_sha256"])
    mask = load_arrays(RESULTS / f"frozen/{task}.npz", record["inputs"]["masks_sha256"])["test_keep"]
    for names, items in record["pairs"].items():
        left, right = names.split("-")
        for key, stored in items.items():
            raw = obs[task+"-test-"+key]
            y = raw[mask[:len(raw)]]
            a, b = [predictions[k][key+"-fixed"] for k in (left, right)]
            x, z = [r2_score(y, p, force_finite=False) for p in (a, b)]
            interval = bootstrap(
                (y, a, b), difference, paired=True, vectorized=True, method="percentile",
                n_resamples=record["draws"], batch=32, rng=np.random.default_rng(record["seed"]),
            )
            np.testing.assert_allclose(
                [stored[k] for k in ("left", "right", "estimate", "ci95_low", "ci95_high", "std", "mean")],
                [x, z, x-z, *interval.confidence_interval, interval.standard_error, interval.bootstrap_distribution.mean()],
                rtol=0, atol=1e-12,
            )
        logging.info("Matched %d target contrasts for %s", len(items), names)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    top = read("probes/paired")
    predictions = {
        k: load_arrays(RESULTS / f"probes/{k}-predictions.npz", top["inputs"][k])
        for k in dict.fromkeys(name for pair in top["pairs"] for name in pair.split("-"))
    }
    verify("top", top, predictions)
    if (RESULTS/"qg_followup/comparison.json").exists():
        qg = read("qg_followup/comparison")["scores"]["diagnostics"]["readout_comparison"]
        raw = load_arrays(RESULTS/"qg_followup/diagnostics.npz", read("qg_followup/assessment")["diagnostics_sha256"])
        verify("qg_exp", qg, {
            "M4a": load_arrays(RESULTS/"probes/M4a-predictions.npz", qg["inputs"]["M4a"]),
            "slim": {k.removeprefix("readout-"): value for k, value in raw.items() if k.startswith("readout-")},
        })


if __name__ == "__main__":
    main()
