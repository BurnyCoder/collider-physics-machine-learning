"""Fixed operating points, paired model comparisons and independent generator samples."""

import numpy as np
import pytest


def test_transfer_cut_is_chosen_only_on_validation_signal_and_includes_ties():
    from collider_ml.evaluation.generator import operating_points

    y = np.array([0, 0, 1, 1, 1, 1, 1])
    val = np.array([200, 300, 4, 2, 1, 2, 3])
    yt = np.repeat([0, 1], 10)
    z = np.repeat([2, 1], 10)
    out = operating_points(y, val, {"pythia": (yt, z), "herwig": (yt, -z)})
    assert out["50"]["threshold"] == 2
    assert out["30"]["threshold"] == 3
    assert out["50"]["val_quark_pass"] == 4
    for target in ("30", "50"):
        assert out[target]["herwig"]["quark"]["pass"] == 0
        # The Wilson interval for zero successes must have a positive upper bound.
        x = out[target]["herwig"]["gluon"]
        assert x["n"] == 10 and x["estimate"] == 0
        assert x["ci95"] == pytest.approx((0, .2775327998628892), abs=1e-10)
    assert out["50"]["pythia"]["gluon"]["pass"] == 10
    assert out["30"]["pythia"]["gluon"]["pass"] == 0
    assert out == operating_points(y, np.minimum(val, 4), {"pythia": (yt, z), "herwig": (yt, -z)})
    for invalid in (val[:-1], val*np.nan):
        with pytest.raises(ValueError):
            operating_points(y, invalid, {"pythia": (yt, z), "herwig": (yt, -z)})


def test_two_generator_samples_are_independent_but_models_are_paired():
    from collider_ml.evaluation.generator import evaluate

    y = np.tile([0, 1], 10)
    s = np.arange(20) / 5. - 2
    n = np.where(y, 15, 23)
    validation = (y, {"m4a": s, "slim": s})
    uniform = (y, n, {"m4a": s, "slim": s})
    temperatures = {"m4a": 1.5, "slim": 1.5}
    panels = {"pythia": uniform, "herwig": uniform}
    out, draws = evaluate(validation, panels, temperatures, repeats=35)
    assert out["pythia"]["count_auc"] == 1
    assert out["pythia"]["m4a"]["loss"]["estimate"] > 0
    assert out["changes"]["m4a"]["intervals"]["nll"]["estimate"] == 0
    assert out["changes"]["m4a"]["intervals"]["nll"]["std"] > 0
    assert out["changes"]["m4a"]["loss"]["se"] == pytest.approx(
        np.sqrt(2)*out["pythia"]["m4a"]["loss"]["se"]
    )
    for name in ("pythia", "herwig", "changes"):
        for record in out[name]["paired"]["intervals"].values():
            assert record["estimate"] == record["std"] == 0
    assert evaluate(validation, panels, temperatures, repeats=35, stored=draws)[0] == out
    # Change M4a only in the second generator. The Pythia paired contrast remains zero.
    y2 = y[:12]
    better = 5*(2*y2-1)
    panels["herwig"] = (y2, n[:12], {"m4a": better, "slim": s[:12]})
    out, _ = evaluate(validation, panels, temperatures, repeats=35)
    assert out["herwig"]["n"] == len(y2)
    assert out["changes"]["paired"]["loss"]["estimate"] == pytest.approx(
        out["herwig"]["paired"]["loss"]["estimate"]
    )
    assert out["changes"]["m4a"]["loss"]["estimate"] < 0
    assert out["changes"]["paired"]["intervals"]["accuracy"]["estimate"] > 0
    for bad in (y2[:5], y2*2, np.ones_like(y2)):
        with pytest.raises(ValueError):
            evaluate(validation, {**panels, "herwig": (bad, n[:12], panels["herwig"][2])}, temperatures, repeats=35)
    with pytest.raises(ValueError):
        evaluate(validation, panels, temperatures, repeats=35, stored={"other": s})
    with pytest.raises(ValueError):
        evaluate(validation, panels, {"slim": 1., "m4a": -1.}, repeats=35)
