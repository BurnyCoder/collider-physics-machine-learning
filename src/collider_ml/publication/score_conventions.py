"""Reconcile historical probability arithmetic, current decisions and mass histogram counts."""

import numpy as np
from scipy.special import expit

from .data import RESULTS, ROOT, read, write
from .tables import table


def compare(raw, target=None, temperature=1.):
    """Compare two binary decision rules, then loss and calibration when labels exist."""
    if raw.shape[-1] != 2 or not np.isfinite(raw).all() or not 0 < temperature < np.inf:
        raise ValueError("Expected finite binary logits and a positive temperature")
    x = raw.reshape(-1, 2).astype(np.float64)
    z = x[:, 1] - x[:, 0]
    # Historical probability clipping and softmax order at 97d7d6f, evaluation/metrics.py.
    scaled = x / temperature
    ex = np.exp(scaled-scaled.max(axis=1, keepdims=True))
    p = ex[:, 1]/ex.sum(axis=1)
    prediction = z >= 0
    edges = np.linspace(0, 1, 16)[1:-1]
    old_bins = np.searchsorted(edges, np.maximum(1-p, p), side="right")
    confidence = expit(np.abs(z)/temperature)
    bins = np.searchsorted(edges, confidence, side="right")
    counts = np.array([len(z), np.count_nonzero(prediction != (p >= .5)), np.count_nonzero(old_bins != bins)])
    if target is None:
        return counts, None
    if target.shape != z.shape or not np.isin(target, [0, 1]).all():
        raise ValueError("Expected one binary label per jet")
    clipped = p.clip(1e-12, 1-1e-12)
    original = -np.where(target == 1, np.log(clipped), np.log(1-clipped)).mean()
    # https://numpy.org/doc/stable/reference/generated/numpy.logaddexp.html
    stable = np.logaddexp(0., np.where(target == 1, -z, z)/temperature).mean()
    ece = np.abs(np.bincount(bins, weights=(prediction == target)-confidence)).sum()/len(z)
    return counts, (np.count_nonzero(p != clipped), original, stable, ece)


def mass_counts(logits, y, mass, upper):
    """Count eligible and in-range rows separately for each side of the JSD comparison."""
    scores = expit(logits[:, 1].astype(float)-logits[:, 0].astype(float))
    selected = (y == 0) & (scores >= np.median(scores[y == 1]))
    # Both endpoints belong to the histogram. https://numpy.org/doc/stable/reference/generated/numpy.histogram.html
    inside = (mass >= 0) & (mass <= upper)
    return (np.count_nonzero(y == 0), np.count_nonzero(inside & (y == 0)),
            np.count_nonzero(selected), np.count_nonzero(inside & selected))


def render(study):
    """Read the preserved arrays, including repeated examples under different conditions."""
    counts, losses, masses, errors = {}, [], [], []

    def collect(group, logits, y=None, metrics=None, scaled=False):
        t = metrics["val_temperature"] if scaled else 1.
        n, values = compare(logits, y, t)
        counts.setdefault(group, np.zeros(3, dtype=np.int64))[:] += n
        if metrics is not None:
            errors.append(abs(values[-1]-metrics["ece_temp_scaled" if scaled else "ece_raw"]))
        return values

    for key, record in study["runs"].items():
        run = record["id"]
        original = read(run)
        with np.load(RESULTS / "frozen" / f"{run}.npz") as a:
            collect("Validation", a["val_logits"], a["val_targets"], original["val_metrics"])
            x, y = a["test_logits"], a["test_targets"]
        rows = [sample["index"] for sample in record["samples"]]
        first = np.column_stack([np.flatnonzero(y == c)[:len(rows)//2] for c in (0, 1)])
        if not rows or rows != first.ravel().tolist():
            raise ValueError(f"{run} example selection differs from the balanced prefix")
        metrics = original["test_metrics"]
        row = [f"[{key}](../../results/{run}.json)"]
        for scaled in (False, True):
            field = "nll_temp_scaled" if scaled else "nll"
            n, old, new, _ = collect("Test (scaled)" if scaled else "Test", x, y, metrics, scaled)
            if abs(old-metrics[field]) > 1e-10 or abs(new-record["full"][field]) > 1e-10:
                raise ValueError(f"{run} {field} no longer matches the original and replay records")
            row += [f"{n:,}", f"{new-old:+.3g}"]
        losses.append(row)
        ds = record["dataset"]
        with np.load(RESULTS / "frozen" / f"{ds}.npz") as panel:
            mass = panel["test_mass"]
        if key == "C1b":
            mass = np.random.default_rng(record["config"]["data"]["control_seed"]).permutation(mass)
        cap = 300 if ds == "top" else 140
        n = mass_counts(x, y, mass, cap)
        if n[2] != record["mass"]["qcd_pass_count_eps50"]:
            raise ValueError(f"{run} median cut count differs")
        masses.append([row[0], cap, *(f"{v:,}" for v in n)])

    qg = RESULTS / "qg_followup"
    followup = read("qg_followup/assessment")
    with np.load(qg / "predictions.npz") as a:
        collect("QG slim validation", a["val_logits"], a["val_targets"], followup["val_metrics"])
        for scaled in (False, True):
            collect("QG slim test, both scales", a["test_logits"], a["test_targets"], followup["test_metrics"], scaled)
    for model in ("m4a", "slim"):
        scores = study["qg"]["transfer"]["herwig"][model]["values"]
        with np.load(qg / f"herwig_{model}.npz") as a:
            for scaled in (False, True):
                collect("Herwig, both scales", a["logits"], a["labels"], scores, scaled)
    for group, pattern, fields in [
        ("Interventions", "ablations/*.npz", ()),
        ("Early Top", "early_top/cell-*.npz", ("initial_logits", "logits")),
        ("Controls", "controls/validation*.npz", ("logits",)),
        ("QG checkpoints", "qg_followup/trajectory.npz", ("logits",)),
    ]:
        for path in sorted(RESULTS.glob(pattern)):
            with np.load(path) as a:
                for field in fields or a.files:
                    collect(group, a[field])
    total = sum(counts.values())
    counts["Total"] = total
    rows = [[key, *(f"{v:,}" for v in values)] for key, values in counts.items()]
    write(ROOT / "reports/reviews/score-conventions.md", "\n\n".join([
        "# Which numerical conventions change the published results?",
        "The [calculation](../../src/collider_ml/publication/score_conventions.py) reads "
        "[archived predictions](../../results/README.md) during the [publication build](../../scripts/regenerate_all.py). "
        "It leaves the original measurements and fitted models unchanged.",
        "## Decisions and confidence bins",
        "The historical probability rule assigns class one at or above one half. The "
        "[current scorer](../../src/collider_ml/evaluation/metrics.py) and [example writer](../../src/collider_ml/training/trainer.py) "
        "compare the two logits directly. A tiny negative margin can round to a probability of one half. "
        "The second check compares the confidence bins from the original probabilities with bins from the "
        "sigmoid of the absolute logit difference divided by temperature. "
        "[Analytic counterexamples](../../tests/test_metric_edgecases.py) cover rounding, ties and common offsets.",
        table(["Archive", "Rows evaluated", "Decision changes", "Bin changes"], rows),
        f"Rows recur across classifiers, states, interventions and temperatures. The largest absolute difference "
        f"from {len(errors)} saved expected calibration errors was {max(errors):.3g}. This comparison uses raw "
        "validation scores and both test scales for the original runs and fresh QG fit, plus both Herwig scales. "
        "Other rows test decisions and bin membership only. See [calibration definitions](../standardized-methods-review.md).",
        "## Probability clipping and log loss",
        "The [historical scorer](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/97d7d6f/src/collider_ml/evaluation/metrics.py) "
        "clipped class-one probabilities before taking logarithms. We compare that formula with "
        "[logit-based loss](../../src/collider_ml/evaluation/evidence.py) on the same full test rows. "
        "Differences give logit-based minus historical mean loss in nats per jet. "
        "Tiny differences also arise from floating-point arithmetic without clipping. T uses the saved validation temperature.",
        table(["Run", "Clipped", "Δ NLL", "Clipped (T)", "Δ NLL(T)"], losses),
        "## Which jets enter the mass histograms?",
        "The passing count applies the signal-median probability cut to class-zero rows. The "
        "[Jensen–Shannon divergence](../../src/collider_ml/evaluation/diagnostics.py) uses only rows from zero through "
        "the stated upper limit, inclusive. The two histograms normalize separately. The [C1b input permutation](cpu-metrics.md) "
        "moves masses with the jet. Its label-zero group mixes physical classes. Distance correlation uses a separate "
        "[block subsample](../standardized-methods-review.md#4-physics-diagnostics).",
        table(["Run", "Upper limit (GeV)", "Class zero", "In histogram", "Passing", "Passing in histogram"], masses),
    ]))
