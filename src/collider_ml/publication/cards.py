"""Generate and fingerprint the cards for models with verified, pinned Hub weights."""

import hashlib
import json

from .data import COLLECTION, HUB, PAGE, REPO, ROOT, write
from .reports import NOTES, fit_description
from .tables import single, table

CARDS = ROOT / "reports/model-cards"
SOURCE = REPO + "/blob/main"
DESCRIPTION = (
    "Simulated jet classification with L-GATr-slim variants, a particle flow network "
    "and a shuffled-label control. Single-seed results with a split audit. "
    "OmniLearned hybrids remain untested."
)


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
    m = r["mass"]
    examples = table(
        [
            "Test row",
            "True class",
            "Predicted",
            "P(class 1)",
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

# {key} · {r["label"]}

**{role}** in a simulation study by Libor “Burny” Burian, Hypercurious Lab.
[Track 1]({REPO}) · [Paper]({SOURCE}/reports/paper.pdf) · [Collection]({COLLECTION}) · [Interactive results]({PAGE})

{purpose}

{task} At most {r["config"]["data"]["max_constituents"]} particles per jet. [Inputs and split definitions]({SOURCE}/docs/datasets.md) · [Model details]({SOURCE}/docs/architecture.md)

## Training and limitations

{fit_description(key, r, d["logs"][key])}

{finding} These exploratory results concern one selected checkpoint. The original study examined test results during development, found repeated inputs across Top splits and failed a shuffled-label control. No confirmed architectural effect, real-detector sensitivity or generalization to other training seeds follows from these numbers. [Independent review]({SOURCE}/reports/reviews/independent-review.md)

## Test results

Of {r["full_n"]:,} test jets, {d["splits"][r["dataset"]]["rounded"]["train_test"]:,} match training inputs. “Exclude train” drops those rows. “Filtered” additionally excludes matches to validation and later test copies, leaving {r["filtered_n"]:,} jets. Matching uses unordered momenta rounded to 0.0001 GeV. Filtering cannot reverse the original training and checkpoint selection.

{single(r)}

Accuracy is a fraction. AUC measures ranking. R50 and R30 are inverse background efficiencies at 50% and 30% signal efficiency. Higher values favor these four metrics. Lower negative log likelihood (NLL in nats), Brier loss and binned calibration error (ECE) are better. T is a temperature fitted on validation and refitted on filtered validation for the filtered column. A dash means unavailable. Percentile intervals use {r["replicates"]:,} class-stratified jet resamples with fixed model and temperature. They omit training, selection and calibration uncertainty.

Background mass and raw signal probability have estimated distance correlation {m["qcd_dcorr"]:.5f} ± {m["qcd_dcorr_se"]:.5f} (block jackknife standard error). The background is {"gluon jets" if qg else "QCD jets"}. [Definitions]({SOURCE}/reports/standardized-methods-review.md) · [Scores]({SOURCE}/results/{run}.json) · [Replay]({SOURCE}/results/_score_audit.json) · [Experiment]({SOURCE}/reports/experiments/{run}/experiment.md)

## Archived examples

These are illustrative predictions with simulation labels, rounded before storage. [Particle inputs and outputs]({HUB}{w["repo"]}/blob/{w["revision"]}/example_outputs.json)

{examples}

## Loading verified weights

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
