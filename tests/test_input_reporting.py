"""Guard the common support, paired sign and identity of the source measurement."""

import pytest

from collider_ml.publication.data import read
from collider_ml.publication.sensitivity import validate


@pytest.mark.parametrize("error", ["weight", "row", "sign", "mass", "interval", "reference"])
def test_inputs_are_bound_to_existing_panels(error):
    physical, conditional = read("_input_domain"), read("_conditional_auc")
    top = conditional["top"]["joint"]
    if error == "weight":
        top["adjusted"]["count"]["auc"] = 1.5
    elif error == "row":
        top["included"][0] -= 1
    elif error == "sign":
        top["adjusted"]["difference"]["auc"] *= -1
    elif error == "mass":
        physical["top"]["test"]["max_test_mass_error_gev"] = 0.1
    elif error == "interval":
        top["adjusted"]["B1"]["interval"][1] += 0.1
    elif error == "reference":
        physical["qg_exp"]["val"]["ordered_p4_sha256"] = "wrong"
    with pytest.raises(ValueError):
        validate(physical, conditional, read("_split_audit"), read("_score_audit")["runs"])


def test_public_summary_agrees_with_the_direct_calculation():
    from collider_ml.publication.sensitivity import generated_sections, verified_inputs

    data = verified_inputs(read("_split_audit"), read("_score_audit")["runs"])
    report = generated_sections({"inputs": data})
    joint = data["conditional"]["top"]["joint"]["adjusted"]["difference"]
    assert f"{joint['auc']:.6f}" in report["ranking"]
    assert all(str(row["version"]) in report["crosscheck"] for row in data["reference"])
