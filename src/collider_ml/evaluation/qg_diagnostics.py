"""Cross-check the QG comparison's secondary results on preserved numerical inputs."""

import numpy as np
from threadpoolctl import threadpool_limits

from collider_ml.publication.data import RESULTS, read

from .control_records import check_numbers, load_arrays
from .evidence import independent_metrics, interval
from .paired_probes import PREFIX, report, slim_predictions
from .reproduction import GAMMAS, drift

SWEEPS = ("joint_spurions", "fixed_lab_spurions")


def double_boost(stack):
    """Do not compare boosted FP64 scores against a single-precision reference."""
    if stack.shape != (len(GAMMAS), 1024, 2) or stack.dtype != np.float64:
        raise ValueError("Missing or altered double precision boost response")
    return drift(stack)


def check_boosts(sweep, raw, y):
    """Recover every original gamma, class decision and distinct flip on the test prefix."""
    if set(sweep) != set(SWEEPS) or not np.array_equal(raw[SWEEPS[0]][0], raw[SWEEPS[1]][0]):
        raise ValueError("Both boosts must start from the same jets")
    recovered = {}
    for kind in SWEEPS:
        stack = raw[kind]
        if stack.shape != (len(GAMMAS), 1024, 2) or stack.dtype != np.float32:
            raise ValueError("Missing or altered boost response")
        details = drift(stack)
        if sweep[kind].keys() != details["gammas"].keys():
            raise ValueError("Boost sweep has a missing or additional setting")
        for g, logits in zip(GAMMAS, stack, strict=True):
            tag = f"gamma_{g:.1f}"
            scores = independent_metrics(y[:len(logits)], logits, 1.)
            actual = {**scores, **details["gammas"][tag], "n_jets": len(logits)}
            check_numbers(sweep[kind][tag], actual)
        recovered[kind] = details
    return recovered


def check_marginal(draws, reported):
    """Compare the original marginal bootstrap with the independent paired implementation."""
    needed = {"r30", "r50", "roc_auc", "accuracy"}
    if set(reported["model_a"]) != needed:
        raise ValueError("Missing marginal interval")
    for key in needed:
        if len(draws[key]) != reported["n_bootstrap"]:
            raise ValueError("Unexpected resample count")
        expected = interval(0., draws[key])
        # Only the bootstrap summaries are present in this part of the production output.
        del expected["estimate"]
        check_numbers(expected, reported["model_a"][key])


def diagnostics(directory, result, arrays, recompute):
    """Check all diagnostics, keeping probe fits and mass calculations out of the report build."""
    data = load_arrays(directory/"diagnostics.npz", result["diagnostics_sha256"])
    y = arrays["test_targets"]
    details = check_boosts(result["boost_sweep"], data, y)
    readouts = {k: v for k, v in data.items() if k.startswith(PREFIX)}
    if data.keys()-readouts.keys() != {"val", "test", "joint_double", *SWEEPS}:
        raise ValueError("Incomplete diagnostic archive")
    details["joint_double"] = double_boost(data["joint_double"])
    check_numbers(details["joint_double"], result["joint_double"])
    if result["linear_probes"] != result["linear_probes_scalar_only"]:
        raise ValueError("The unextended model supplies the same scalar readout twice")
    info = read("probes/observables")
    for split in ("val", "test"):
        if (
            data[split].dtype != np.float32 or data[split].shape != (10_000, 96)
            or not np.isfinite(data[split]).all()
            or info["panels"]["qg_exp-"+split]["panel_sha256"] != result["provenance"][split+"_panel_sha256"]
        ):
            raise ValueError("Readout panel or representation changed")
    if recompute:
        from .diagnostics import compute_mass_sculpting_audit, run_linear_probes

        panel = load_arrays(RESULTS/"frozen/qg_exp.npz", read("_split_audit")["qg_exp"]["panel_sha256"])
        mass = compute_mass_sculpting_audit(
            y, arrays["test_logits"], panel["test_mass"], mass_window=(25., 55.), jsd_range=(0., 140.),
        )
        check_numbers(mass, result["mass_sculpting"])
        targets = load_arrays(RESULTS/"probes/observables.npz", info["arrays_sha256"])

        def observables(split):
            # Use only the original observables. The extra FastJet targets are a separate analysis.
            prefix = "qg_exp-"+split+"-"
            return {k[len(prefix):]: v for k, v in targets.items()
                    if k.startswith(prefix) and not k.startswith(prefix+"kt_")}

        with threadpool_limits(limits=1):
            values = run_linear_probes(data["val"], observables("val"), data["test"], observables("test"))
            expected = slim_predictions(data, values)
        if expected.keys() != readouts.keys():
            raise ValueError("Unexpected fixed-penalty readout set")
        for k, prediction in expected.items():
            np.testing.assert_allclose(prediction, readouts[k], rtol=0, atol=1e-8)
        if values.keys() != result["linear_probes"].keys():
            raise ValueError("Incomplete set of readouts")
        check_numbers(values, result["linear_probes"])
    return {
        "readouts": len(result["linear_probes"]),
        "readout_comparison": report("qg_exp", readouts),
        "boost": {k: {"n": v["n"], "any_flips": v["any_flips"],
                      "max_change": max(r["abs_prob_err_max"] for r in v["gammas"].values())}
                  for k, v in details.items()},
    }
