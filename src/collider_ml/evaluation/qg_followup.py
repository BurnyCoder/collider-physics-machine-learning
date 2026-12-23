"""Fixed-width QG follow-up. See reports/reviews/qg-comparison-plan.md."""

import numpy as np
from sklearn.metrics import roc_auc_score

from collider_ml.publication.data import RESULTS, ROOT

from .ablation import paired_loss
from .evidence import binary_scores, bootstrap, independent_metrics, interval

RUN = "qg_slim_followup_s42"
DIRECTORY = RESULTS / "qg_followup"
REFERENCE = "t1_m4a_qg_exp_muon_reg_s42"
PREFIX = 64_000
STEPS = tuple(range(5_000, 100_001, 5_000))
WEIGHTS = "BurnyCoder/collider-ml-qg-slim-followup-s42"


def configuration():
    """Only change the run ID. Keep the two original recipes under separate names."""
    from collider_ml.pipeline import load_yaml_config

    cfg = load_yaml_config(ROOT / "configs/t1_b5a_qg_exp.yaml")
    main = load_yaml_config(ROOT / "configs/t1_m4a_qg_exp.yaml")
    train = cfg["training"]
    fields = ("dataset", "seed", "data", "training", "optimizer", "loss", "evaluation")
    widths = {k: v for k, v in cfg["model"].items() if k != "type"}
    if (
        any(main[field] != cfg[field] for field in fields)
        or any(main["model"][k] != v for k, v in widths.items())
        or cfg["model"]["type"] != "lgatr_slim" or main["run_id"] != REFERENCE
        or cfg["seed"] != 42 or cfg["dataset"] != "qg_exp" or cfg["data"]["max_constituents"] != 128
        or train["max_val_batches"] * train["eval_batch_size"] != PREFIX
        or train["val_interval_steps"] != STEPS[0] or train["max_steps"] != STEPS[-1]
        or train["batch_size"] * train["grad_accum_steps"] != 128
        or cfg["evaluation"]["bootstrap_samples"] != 2000
        or any(cfg["data"].get(k) for k in ("shuffle_test_features", "shuffle_labels", "shuffle_features"))
    ):
        raise ValueError("QG configurations differ from the announced design")
    return dict(cfg, run_id=RUN)


def verify_inputs(data, expected, *, fit_only):
    """Check all ordered features and targets before optimization or assessment."""
    from collider_ml.pipeline import _panel_digest

    if fit_only and any(data.get(k) is not None for k in ("test_ds", "test_loader", "boost_loader")):
        raise ValueError("No assessment data allowed in the fit")
    for split in (("train", "val") if fit_only else ("train", "val", "test")):
        if _panel_digest(data[split+"_ds"]) != expected[split]:
            raise ValueError(f"{split} inputs differ from checked QG rows")


def check_epochs(order, size, expected):
    """The eight epochs are integer passes through all rows for the QG loss."""
    if (
        order.ndim != 1 or order.dtype.kind not in "ui" or size < 1 or expected < size
        or len(order) != expected or expected % size or order.min() < 0 or order.max() >= size
    ):
        raise ValueError("Unexpected row trace")
    for rows in order.reshape(-1, size):
        if not (np.bincount(rows.astype(np.int64), minlength=size) == 1).all():
            raise ValueError("An epoch repeated a row or left one out")
    return expected // size


def choose_winner(labels, states, steps):
    """Reconstruct selection without rounding and check each AUC by rank sums."""
    if (
        labels.ndim != 1 or states.shape != (len(steps), len(labels), 2)
        or not len(steps) or not np.all(np.diff(steps) > 0) or not np.isfinite(states).all()
    ):
        raise ValueError("Invalid validation record or step grid")
    scores = []
    for state in states:
        score = float(roc_auc_score(labels, binary_scores(state)))
        ref = independent_metrics(labels, state, 1.)["roc_auc"]
        if abs(score - ref) > 1e-12:
            raise ValueError("Rank sum and ROC integration disagree")
        scores.append(score)
    # Strict improvement in the trainer means the first maximum wins.
    return steps[int(np.argmax(scores))], scores


def pair_scores(
    labels, main, baseline, main_temperature, baseline_temperature, *, repeats=2000, stored=None, marginals=None,
):
    """M4a minus the unfused slim baseline at the same jet indices and class counts."""
    if main.shape != baseline.shape or main.shape != (len(labels), 2) or repeats < 2:
        raise ValueError("Both models must have two logits on the same panel")
    a, b = binary_scores(main), binary_scores(baseline)
    left = independent_metrics(labels, a, main_temperature)
    right = independent_metrics(labels, b, baseline_temperature)
    signed = np.where(labels == 1, -1., 1.)
    changes = np.logaddexp(0., signed*a) - np.logaddexp(0., signed*b)
    loss = paired_loss(changes, labels)
    # Identical generator, seed, label vector and draw order pair the resamples.
    if stored is None:
        x = bootstrap(labels, a, main_temperature, repeats, 42)
        y = bootstrap(labels, b, baseline_temperature, repeats, 42)
        if marginals is not None:
            from .qg_diagnostics import check_marginal

            check_marginal(x, marginals[0])
            check_marginal(y, marginals[1])
        draws = {k: x[k] - y[k] for k in x}
    else:
        draws = stored
    expected = {"nll", "nll_temp_scaled", "accuracy", "roc_auc", "r30", "r50"}
    if set(draws) != expected or any(
        values.shape != (repeats,) or not np.isfinite(values).all() for values in draws.values()
    ):
        raise ValueError("Invalid or incomplete paired draws")
    paired = {k: interval(left[k] - right[k], draws[k]) for k in draws}
    if abs(loss["estimate"] - paired["nll"]["estimate"]) > 1e-12:
        raise ValueError("Unpaired mean in analytic check")
    main_correct, slim_correct = (a >= 0) == labels, (b >= 0) == labels
    report = {
        "m4a": left, "slim": right, "loss": loss, "paired": paired,
        "seed": 42, "draws": repeats, "n": len(labels),
        "m4a_only_correct": int((main_correct & ~slim_correct).sum()),
        "slim_only_correct": int((slim_correct & ~main_correct).sum()),
        "classes": {
            name: {
                "n": int((labels == i).sum()),
                "loss_delta": float(changes[labels == i].mean()),
                "accuracy_delta": float(
                    main_correct[labels == i].mean() - slim_correct[labels == i].mean()
                ),
            }
            for i, name in enumerate(("gluon", "quark"))
        },
    }
    return report, draws
