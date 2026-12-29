"""Generate and fingerprint the cards for models with verified, pinned Hub weights."""

import hashlib
import json

from .attribution import label, tagged
from .data import COLLECTION, HUB, PAGE, REPO, ROOT, write
from .head_to_head import comparison, key_text, qg_comparison
from .reports import NOTES, fit_description
from .tables import single, table

CARDS = ROOT / "reports/model-cards"
SOURCE = REPO + "/blob/main"
DESCRIPTION = (
    "Simulated jets · L-GATr-slim variants, a particle flow network and shuffled-label controls. "
    "One benchmark seed. OmniLearned remains untested here."
)


def matched(d, key):
    """Keep local contrasts next to individual metrics. Never pool different tasks."""
    overview = (
        "[Petitjean et al.](https://arxiv.org/abs/2512.17011) developed L-GATr-slim. "
        "Our implementation adds scalar–vector coupling and a rest-frame pair bias in the "
        "extended models. B1 uses the prior backbone. B2 widens its scalar channels. "
        "The training recipes and fitted weights are local."
    )
    body = ["## Comparison on the same task", overview]
    if key == "M4a":
        q = d["qg"]
        body.append("The fresh L-GATr-slim baseline uses the same particle identity inputs "
                    "as M4a. The earlier paused B5a fit has no test score. "
                    f"[Protocol and release stages]({SOURCE}/reports/reviews/qg-comparison.md)")
        if "comparison" in q:
            body.extend([
                f"**Bold** marks the better point estimate. Each difference subtracts the right "
                f"model from the left. Intervals use {q['comparison']['draws']:,} paired "
                "class-stratified bootstrap draws per simulation at fixed temperatures. "
                "Accuracy differences are percentage points. ECE spread is descriptive. "
                "Raw log loss is the primary comparison.",
                "### Pythia test jets", qg_comparison(q),
            ])
            if "slim" in q["receipts"]:
                body.extend(["### Herwig test jets with frozen weights", qg_comparison(q, True)])
        else:
            body.append("The new between-model test comparison is pending.")
    elif key == "C1a":
        lo, hi = d["controls"]["band"]
        body.extend([
            "C1a uses our extended architecture with smooth pair floors, no dropout and shuffled training labels. "
            "C1b permutes the inputs of M2v2 at test time. Neither is an efficacy baseline. "
            "The original control criterion concerns the AUC band. "
            f"[Protocol]({SOURCE}/reports/preregistration.md) · "
            f"[Control investigation]({SOURCE}/reports/reviews/validation-controls.md)",
            table(["Top test", "AUC", f"In [{lo:.2f}, {hi:.2f}]?", "Raw log loss", "Accuracy"], (
                [name, f"{r['roc_auc']:.6f}", "—" if name == "M2v2" else
                 ("Yes" if lo <= r["roc_auc"] <= hi else "No"),
                 f"{r['nll']:.6f}", f"{r['accuracy']:.3%}"]
                for name in ("C1a", "C1b", "M2v2") for r in [d["runs"][name]["full"]]
            )),
        ])
    else:
        if key == "C2":
            body.append("The PFN here adapts the particle flow network of "
                        "[Komiske, Metodiev and Thaler](https://arxiv.org/abs/1810.05165).")
        ours = "M2v2" if key == "M2v2" else "M2v3"
        baseline = key if key in ("B1", "B2", "C2") else "B2"
        body.extend([
            "Full Top test sample. " + key_text(d),
            comparison(d, ours, baseline, "full"),
            "The earlier M2v2 and later M2v3 fits both restarted mid-pass. B1 and B2 ran "
            "continuously. Equal training budgets need not give the same distribution of "
            f"row visits. [Training records]({SOURCE}/reports/reviews/training-records.md) · "
            f"[All paired comparisons]({SOURCE}/reports/reviews/direct-comparisons.md) · "
            f"[Stricter exclusions]({SOURCE}/reports/reviews/top-source-overlap.md)",
        ])
    return tagged("\n\n".join(body))


def card(d, key):
    """Preserve the released license metadata and describe each task and control."""
    r = d["runs"][key]
    w = r["weights"]
    if not w:
        raise ValueError(f"{key} reused another run's parameters")
    equiv = "\n  - lorentz-equivariant" if key != "C2" else ""
    role = "Negative control" if key == "C1a" else r["role"].capitalize()
    run = r["id"]
    qg = r["dataset"] == "qg_exp"
    task = (
        "[Pythia light-flavor jets](https://zenodo.org/records/3164691) on a local file split. "
        "Gluon = 0, Quark = 1. Inputs include approximate massless four-momenta, coarse particle "
        "identities and charge."
        if qg
        else "[Top Tagging Reference Dataset](https://zenodo.org/records/2603256). QCD = 0, "
        "hadronic top = 1. Inputs derive from constituent four-momenta."
    )
    purpose, finding, _ = NOTES[key]
    if key == "C1a":
        purpose += f" Training permutation seed {r['config']['data']['control_seed']}. Do not use this control for tagging."
    if key != "C2":
        task += (
            " Equivariance refers to the intended joint action on the retained particles "
            "and reference vectors. Finite precision, selection and fixed references limit symmetry."
        )
    # These are the original numerical fits. Filtering QG does not remove any rows.
    if qg:
        task += (
            " The filtered analysis reoptimizes temperature on the same validation rows. "
            "This can slightly change calibrated scores even though no jet was removed. "
            "The generator comparison keeps the original Pythia temperatures fixed. "
            "R50 and R30 use each sample’s ROC curve. The separate cut-transfer analysis "
            "applies unchanged Pythia validation thresholds to both simulations. "
            f"[Thresholds and pass counts]({SOURCE}/reports/reviews/qg-comparison.md)."
        )
    m = r["mass"]
    examples = table(
        [
            "Test row",
            "True class",
            "Predicted",
            "Raw P(class 1)",
            "Mass (GeV)",
            "pT (GeV)",
            "Particles",
        ],
        [
            [
                s["index"],
                s["true_name"],
                s["pred_name"],
                f"{s['probabilities'][1]:.5f}",
                s["jet_mass"],
                s["jet_pt"],
                s["multiplicity"],
            ]
            for s in r["samples"]
        ],
    )
    return f"""---
license: mit
tags:
  - collider-physics
  - high-energy-physics
  - jet-tagging{equiv}
  - pytorch
---

# {label(key)} · {r["label"]}

**{role}** in a simulation study by Libor “Burny” Burian, Hypercurious Lab.
[Track 1]({REPO}) · [Paper]({SOURCE}/reports/paper.pdf) · [Collection]({COLLECTION}) · [Interactive results]({PAGE})

{tagged(purpose)}

{task} At most {r["config"]["data"]["max_constituents"]} particles per jet. [Inputs and split definitions]({SOURCE}/docs/datasets.md) · [Model details]({SOURCE}/docs/architecture.md)

## Training and limitations

{fit_description(key, r, d["logs"][key])} [Run record]({SOURCE}/results/{run}.json) · [Training logs and checkpoint identifiers]({SOURCE}/results/_provenance.json)

{tagged(finding)} These exploratory results concern one selected checkpoint. The original study examined test results during development, found repeated inputs across Top splits and failed a shuffled-label control. No confirmed architectural effect, real-detector sensitivity or generalization to other training seeds follows from these numbers. [Independent review]({SOURCE}/reports/reviews/independent-review.md)

{matched(d, key)}

## Test results

Of {r["full_n"]:,} {"Pythia" if qg else "Top"} test jets, {d["splits"][r["dataset"]]["rounded"]["train_test"]:,} match training inputs. “Exclude train” drops those rows. “Filtered” additionally excludes matches to validation and later test copies, leaving {r["filtered_n"]:,} jets. Matching uses unordered momenta rounded to 0.0001 GeV. Filtering cannot reverse the original training and checkpoint selection.

{single(r)}

The [independent score checks]({SOURCE}/reports/reviews/cpu-metrics.md) give half credit for tied signal and background scores and explain the historical M2v2 interval discrepancy.

Accuracy in this table is a fraction. AUC measures ranking. R50 and R30 are inverse background efficiencies at 50% and 30% signal efficiency. Higher values favor these four metrics. Lower negative log likelihood (NLL in nats), Brier loss and binned calibration error (ECE) are better. ECE compares accuracy with predicted-class confidence within bins. Its value depends on the bins and the sample. T is a temperature fitted on validation and refitted on filtered validation for the filtered column. A dash means unavailable. Percentile intervals use {r["replicates"]:,} class-stratified jet resamples with fixed model and temperature. They omit training, selection and calibration uncertainty.

On a random subsample of {"Pythia gluon jets" if qg else "QCD jets"} from the full test panel, reconstructed mass and raw signal probability have estimated distance correlation {m["qcd_dcorr"]:.5f} ± {m["qcd_dcorr_se"]:.5f} (block jackknife standard error). [Block design]({SOURCE}/reports/standardized-methods-review.md#4-physics-diagnostics) · [Probability clipping and histogram counts]({SOURCE}/reports/reviews/score-conventions.md) · [Scores]({SOURCE}/results/{run}.json) · [Replay]({SOURCE}/results/_score_audit.json) · [Experiment]({SOURCE}/reports/experiments/{run}/experiment.md)

## Archived examples

These are the lowest row indices within each class of the {"Pythia" if qg else "Top"} test sample. Class one denotes {"quark" if qg else "hadronic top"}. The selection balances classes by design. Probabilities are rounded and uncalibrated. The example files show a capped list of particle coordinates and transverse momenta. Reconstructing the model input requires the source dataset. [Archived values]({HUB}{w["repo"]}/blob/{w["revision"]}/example_outputs.json) · [Selection and formatting]({SOURCE}/src/collider_ml/training/trainer.py)

{examples}

## Loading verified weights

The [separate CPU check]({SOURCE}/reports/reviews/independent-2026-12-29.md) compares raw validation scores and class decisions for each release. Agreement on a class can coexist with differences in scores. See the [fixed tolerance and sample]({SOURCE}/reports/reviews/validation-sample-plan.md).

Follow [setup and dataset preparation]({SOURCE}/docs/reproducibility.md) in the repository checkout. With the validation cache present, run the following in the project environment. The helper verifies the model digest, loads it on CPU and reports raw probabilities on a validation jet.

```python
from collider_ml.release import validation_example

print(validation_example("{key}"))
```

[Weights and configuration]({HUB}{w["repo"]}/tree/{w["revision"]}) · [Loader]({SOURCE}/src/collider_ml/release.py) · [Checkpoint evidence]({SOURCE}/results/_provenance.json)

Run `{run}` · Weight file SHA-256 `{w["weights_sha256"]}`
"""


def receipts(d):
    """Derive expected card hashes before publishing. Remote commits are verified separately."""
    return {
        r["weights"]["repo"]: {
            "run": r["id"],
            "weight_revision": r["weights"]["revision"],
            "card_sha256": hashlib.sha256(card(d, key).encode()).hexdigest(),
        }
        for key, r in d["runs"].items()
        if r["weights"]
    }


def render(d):
    """Retain local, reviewable copies of the exact card bodies."""
    for key, r in d["runs"].items():
        if r["weights"]:
            write(CARDS / f"{r['id']}.md", card(d, key))
    write(CARDS / "manifest.json", json.dumps(receipts(d), indent=2))
