"""Verify the frozen readout data and publish every observed method and control."""

import numpy as np
from scipy.stats import spearmanr

from collider_ml.evaluation.control_records import load_arrays
from collider_ml.evaluation.evidence import digest
from collider_ml.evaluation.probe_check import (
    BASIC,
    MODELS,
    REPEATS,
    RESAMPLE,
    SEED,
    SUBSTRUCTURE,
    TARGETS,
    TAUS,
    design_matrices,
    scoring,
)

from .data import RESULTS, ROOT, read
from .tables import table

FOLDER = RESULTS / "probes"
MODES = ("fixed", "permuted", "constant")


def checked_probes():
    """Confirm source rows, archive digests and held-out scores before making tables."""
    record = read("probes/observables")
    if record["reference_source"] != digest(ROOT / "scripts/fastjet_tau.cc"):
        raise ValueError("Check FastJet reference source")
    obs = load_arrays(FOLDER / "observables.npz", record["arrays_sha256"])
    panels = record["panels"]
    for task, key, r in (("top", "M2v3", 0.8), ("qg_exp", "M4a", 0.4)):
        for split in ("val", "test"):
            name = task+"-"+split
            group = panels[name]
            if (
                group["panel_sha256"] != read(f"replay/{key}")[split]["panel_sha256"]
                or group["radius"] != r
            ):
                raise ValueError("Incorrect inputs or radius")
            for target in TAUS:
                x, y = obs[name+"-"+target], obs[name+"-kt_"+target]
                row = group["targets"][target]
                diff = np.abs(x - y)
                if len(diff) != SUBSTRUCTURE or len(diff) != row["n"]:
                    raise ValueError(f"{name} substructure prefix changed")
                np.testing.assert_allclose(
                    [row["mae"], row["max"], row["spearman"]],
                    [diff.mean(), diff.max(), spearmanr(x, y).statistic], rtol=0, atol=1e-12,
                )
    results = {}
    for model in MODELS:
        if not (FOLDER / f"{model}.json").exists():
            continue
        data = read(f"probes/{model}")
        receipt, source = data["receipt"], read(f"replay/{model}")
        task = data["task"]
        if (
            data["observables_sha256"] != record["arrays_sha256"]
            or data["masks_sha256"] != read("_split_audit")[task]["panel_sha256"]
            or (data["seed"], data["permutation_seed"], data["repeats"]) != (RESAMPLE, SEED, REPEATS)
            or receipt["release"] != source["release"] or receipt["run_id"] != source["run_id"]
            or set(data["scores"]) != set(TARGETS)
        ):
            raise ValueError(f"Unverified probe record for {model}")
        for split in ("val", "test"):
            if (
                receipt[split]["panel_sha256"] != panels[task+"-"+split]["panel_sha256"]
                or receipt[split]["replay_sha256"] != source[split]["replay_sha256"]
            ):
                raise ValueError(f"Changed {model} source")
        x, _ = design_matrices(load_arrays(FOLDER / f"{model}.npz", receipt["feature_sha256"]))
        if x.shape[1] != data["width"]:
            raise ValueError("Probe width differs from saved inputs")
        original = read(receipt["run_id"])["linear_probes"]
        for k in BASIC + TAUS:
            row = data["replay"][k]
            if row["best_alpha"] != original[k]["best_alpha"] or abs(row["r2"] - original[k]["r2"]) > 1e-8:
                raise ValueError(f"Failed historical probe reproduction for {model}/{k}")
        masks = load_arrays(RESULTS / f"frozen/{task}.npz", data["masks_sha256"])
        vectors = load_arrays(FOLDER / f"{model}-predictions.npz", data["predictions_sha256"])
        points = scoring(task, obs, masks, vectors, resample=False)
        for k, point in points.items():
            stored = data["scores"][k]
            for field, a in point.items():
                if field in MODES:
                    val = stored[field]
                    np.testing.assert_allclose(val["estimate"], a["estimate"], rtol=0, atol=1e-12)
                    if len(val["ci95"]) != 2 or not (np.isfinite(val["ci95"]).all() and val["ci95"][0] <= val["ci95"][1] <= 1):
                        raise ValueError("Invalid probe interval")
                else:
                    np.testing.assert_allclose(stored[field], a, rtol=0, atol=1e-12)
        results[model] = data
    return {"panels": panels, "records": results}


def shapes(info):
    rows = []
    for name, group in info["panels"].items():
        for k, row in group["targets"].items():
            rows.append([
                name, group["radius"], k, f"{row['n']:,}", f"{row['mae']:.6f}",
                f"{row['max']:.6f}", f"{row['spearman']:.6f}",
            ])
    return table(["Prefix", "Radius", "Target", "Jets", "Mean abs. Δ", "Max abs. Δ", "Rank correlation"], rows)


def interpretation(info):
    """Report the same ratio on both tasks, independent of the number of fits completed."""
    panels = info["panels"]
    top, qg = (panels[k+"-test"]["targets"]["tau32"] for k in ("top", "qg_exp"))
    text = (
        f"On {top['n']:,} Top and {qg['n']:,} QG test jets, the rank correlations between local and "
        f"FastJet τ₃/τ₂ were {top['spearman']:.4f} and {qg['spearman']:.4f}. "
        "These observables are sensitive to the definition. "
        f"Fixed-penalty and control readouts are available for {len(info['records'])} of {len(MODELS)} taggers."
    )
    if "M2v3" in info["records"]:
        # Compare the same two target definitions used above. Report both controls
        # on the very same reference target and never choose a target by score.
        s = info["records"]["M2v3"]["scores"]
        mass, local, kt = (s[k] for k in ("jet_mass", "tau32", "kt_tau32"))
        text += (
            f"\n\nAfter excluding repeated jets and matches to earlier splits, a ridge regression "
            f"on M2v3 features gave test R² {mass['fixed']['estimate']:.4f} for mass "
            f"({mass['n_test']:,} jets). For τ₃/τ₂ ({kt['n_test']:,} jets), R² was "
            f"{local['fixed']['estimate']:.4f} using local axes and {kt['fixed']['estimate']:.4f} "
            f"using exclusive kₜ axes in FastJet. For this last target, permuting validation "
            f"targets gave {kt['permuted']['estimate']:.4f} and predicting their mean gave "
            f"{kt['constant']['estimate']:.4f}. Negative R² means greater squared error than "
            "predicting the test mean. The two definitions have different target variances. "
            "Recovering a property from features cannot establish that it drives classification."
        )
    return text


def readouts(info):
    """Keep local, standardized and permuted-target readouts alongside the older fits."""
    content = [interpretation(info)]
    if not info["records"]:
        return content[0]
    content.append(
        f"The first two score columns share the original samples and scaler. The remaining "
        f"columns use the retained rows and target-specific scaler. Brackets give 95% intervals "
        f"from {REPEATS:,} common test resamples per length at seed {RESAMPLE}. "
        f"The control permutation seed is {SEED}. A dash means no historical fit. "
        "In rows marked kt, the target uses [exclusive axes](../../scripts/fastjet_tau.cc)."
    )

    def estimate(v):
        a, b = v["ci95"]
        return f"{v['estimate']:.4f} [{a:.4f}, {b:.4f}]"

    for k, data in info["records"].items():
        content.extend([
            f"### {k}",
            f"[Readout record](../../results/probes/{k}.json) · [Frozen matrices](../../results/probes/{k}.npz) · [Predictions](../../results/probes/{k}-predictions.npz)",
        ])
        rows = []
        for name, row in data["scores"].items():
            old = data["replay"].get(name)
            rows.append([
                name, f"{row['n_val']:,}/{row['n_test']:,}",
                f"{old['r2']:.4f}" if old else "—", f"{row['full']:.4f}" if old else "—",
                *(estimate(row[mode]) for mode in MODES),
            ])
        content.append(table(["Target", "Kept val/test", "RidgeCV", "Penalty 1", "Retained", "Permuted", "Intercept"], rows))
    return "\n\n".join(content)
