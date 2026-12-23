"""Independent arithmetic checks of contrasts, adjustment and uncertainty boundaries."""

import numpy as np
import pytest


def test_loss_sign_and_scale_use_double_precision():
    from collider_ml.evaluation.factorial_estimates import losses

    y = np.array([0, 0, 1, 1], dtype="u1")
    z = np.array([[0, -1000], [1, 0], [2, 1], [0, -1000]], dtype="f4")
    np.testing.assert_allclose(losses(y, z), [0, np.log1p(np.exp(-1)), np.log1p(np.exp(1)), 1000])
    for malformed in (z[:3], z[:, 1], z*np.nan, z.reshape(-1, 1)):
        with pytest.raises(ValueError):
            losses(y, malformed)
    with pytest.raises(ValueError):
        losses(y*2, z)


def test_main_effects_and_difference_of_differences():
    from collider_ml.evaluation.factorial_estimates import contrasts

    # L(c,p) = 5 - 2c + 3p + 4cp. Average effects are 0 and 5, interaction is 4.
    data = {"11": 10., "00": 5., "01": 8., "10": 3.}
    expected = {"C": 0., "P": 5., "CP": 4., "C0": -2., "C1": 2., "P0": 3., "P1": 7., "joint": 5.}
    assert contrasts(data) == expected
    matrix = contrasts({k: np.array([x, 2*x]) for k, x in data.items()})
    for k, x in expected.items():
        np.testing.assert_array_equal(matrix[k], [x, 2*x])
    for invalid in ({"11": 1}, {**data, "01": np.nan}, {**data, "01": np.array([1])}):
        with pytest.raises(ValueError):
            contrasts(invalid)


def test_incomplete_design_cannot_give_a_formal_result():
    from collider_ml.evaluation.factorial_estimates import inference

    with pytest.raises(ValueError):
        inference({key: np.full(7, -1.) for key in ("C", "P", "CP")})
    with pytest.raises(ValueError):
        inference({"C": np.ones(8)})
    with pytest.raises(ValueError):
        inference({"C": np.ones(8), "P": np.ones(8), "CP": np.full(8, np.nan)})


def test_holm_two_sided_sign_probabilities_and_zero_ties():
    from collider_ml.evaluation.factorial_estimates import inference

    out = inference({"C": -np.ones(8), "P": np.r_[np.ones(7), 0.], "CP": np.zeros(8)})
    assert out["C"]["negative"] == out["C"]["nonzero"] == 8
    assert out["C"]["p_raw"] == 2/256
    assert out["C"]["p_holm"] == 6/256
    assert out["C"]["probability_ci"] == pytest.approx((.025**(1/8), 1.))
    assert out["C"]["direction"] == "negative"
    assert out["P"]["p_raw"] == 2/128
    assert out["P"]["p_holm"] == 4/128
    assert out["P"]["direction"] == "positive"
    assert out["P"]["ties"] == 1
    assert out["CP"]["probability_ci"] is None and out["CP"]["direction"] is None
    assert out["CP"]["p_holm"] == 1.
    # A rare extreme effect can reverse the mean without changing the majority of signs.
    out = inference({"C": np.r_[-np.ones(7), 999], "P": np.ones(8), "CP": np.ones(8)})
    assert out["C"]["p_raw"] == (2+2*8)/256
    assert out["C"]["p_holm"] == (2+2*8)/256
    assert not out["C"]["direction"] and out["C"]["contradicts"]
    assert out["CP"]["contradicts"] is None


def test_jet_intervals_average_over_seed_before_resampling():
    from collider_ml.evaluation.factorial_estimates import aggregate

    labels = np.tile([0, 1], 6)
    isolated = {"11": np.arange(12), "10": np.arange(12), "00": np.zeros(12), "01": np.zeros(12)}
    identical = aggregate(labels, [isolated]*8)
    c = identical["contrasts"]["C"]
    assert c["mean"] == c["median"] == 5.5 and c["sd"] == 0
    assert c["jet"]["se"] == pytest.approx(np.sqrt(14/12))
    assert c["jet"]["estimate"] == c["mean"]
    assert identical["tests"]["C"]["direction"] == "positive"
    # Seven complete blocks can describe progress but must not issue formal tests.
    partial = aggregate(labels, [isolated]*7)
    assert partial["tests"] is None and "jet" not in partial["contrasts"]["C"]
    assert aggregate(labels, [])["tests"] is None
    bad = {**isolated, "10": np.zeros(8)}
    with pytest.raises(ValueError):
        aggregate(labels, [isolated]*7+[bad])



def test_sign_counts_and_holm_agree_with_base_r_for_all_tie_counts():
    """Reference script scripts/verify_factorial_sign.R, regenerated independently."""
    import csv
    from pathlib import Path

    from collider_ml.evaluation.factorial_estimates import inference
    from collider_ml.evaluation.metrics import holm_bonferroni

    checked = set()
    with (Path(__file__).parent / "fixtures/factorial_sign.tsv").open() as source:
        for row in csv.DictReader(source, delimiter="\t"):
            k, n = int(row["negative"]), int(row["nonzero"])
            checked.add((k, n))
            v = np.repeat([-1., 1., 0.], [k, n-k, 8-n])
            result = inference({key: v for key in ("C", "P", "CP")})["C"]
            assert result["p_raw"] == float(row["p"])
            if n:
                expected = [float(row["lower"]), float(row["upper"])]
                np.testing.assert_allclose(result["probability_ci"], expected, rtol=0, atol=1e-11)
            else:
                assert result["probability_ci"] is None
            family = {k: float(row[k]) for k in ("p", "other1", "other2")}
            assert holm_bonferroni(family)["p"]["p_holm"] == float(row["holm"])
    assert checked == {(k, n) for n in range(9) for k in range(n+1)}
