"""Verify or mirror the public GitHub study on the existing Hub collection.

Only a published main revision can be mirrored. Never uploads working files.
See https://huggingface.co/docs/huggingface_hub/guides/upload
"""

import argparse
import csv
import hashlib
import io
import json
import logging
import subprocess
import zipfile

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from collider_ml.publication.data import COHORT, COLLECTION, METRICS, REPO, ROOT

DATASET = "BurnyCoder/collider-ml-reproduction"
SLUG = COLLECTION.split("collections/")[-1]
GITHUB = "https://github.com/BurnyCoder/collider-physics-machine-learning.git"
DIRECTORIES = {
    "assets",
    "configs",
    "docs",
    "paper",
    "reports",
    "results",
    "scripts",
    "site",
    "src",
    "tests",
}
ROOT_FILES = {
    "README.md",
    "AGENTS.md",
    "pyproject.toml",
    "uv.lock",
    ".env.example",
    ".python-version",
}


def git(*args):
    """Use only the requested checkout, even if a different remote is configured."""
    return subprocess.check_output(["git", *args], cwd=ROOT)


def qg_rows(data):
    """Keep the original M4a row just once and add only assessed models on each test panel."""
    from collider_ml.evaluation.qg_followup import REFERENCE, RUN

    qg = data["qg"]
    out = []
    if "comparison" in qg:
        c = qg["comparison"]
        out.append(["Slim", RUN, "qg_exp", "full", c["n"], *(c["slim"][k] for k in METRICS)])
    for model, run_id, label in (("m4a", REFERENCE, "M4a"), ("slim", RUN, "Slim")):
        if model in qg["receipts"]:
            h = qg["transfer"]["herwig"]
            out.append([label, run_id, "qg_herwig", "retained", h["n"], *(h[model]["values"][k] for k in METRICS)])
    return out


def top_sensitivity_rows(report):
    """Keep all cumulative exclusions, even if multiple rules keep identical rows."""
    outputs = []
    for k in ("truth", "three", "lead"):
        panel = report["panels"][k]
        for key, scores in panel.get("values", {}).items():
            if scores.keys() != METRICS.keys() - {"nll_temp_scaled"}:
                raise ValueError("Expected uncalibrated Top results")
            outputs.append([key, COHORT[key][0], "top", "filtered_"+k, sum(panel["class_counts"]),
                            *(scores.get(metric) for metric in METRICS)])
    return outputs


def content(revision):
    """Materialize an allowlisted Git tree and one machine-readable measurements table."""
    out = {}
    # Most payloads are already compressed NPZ files. Git's store-only option
    # avoids recompressing them to immediately extract the same bytes in memory.
    # https://git-scm.com/docs/git-archive
    with zipfile.ZipFile(io.BytesIO(git("archive", "--format=zip", "-0", revision))) as tree:
        for path in tree.namelist():
            if path.endswith("/") or (
                path not in ROOT_FILES and path.split("/")[0] not in DIRECTORIES
            ):
                continue
            if path.endswith((".key", ".pem", ".env", ".pt", ".safetensors")) or (
                ".env" in path and path != ".env.example"
            ):
                raise ValueError(f"Unexpected private or training artifact in {path}")
            out[f"study/{path}"] = tree.read(path)

    audit = json.loads(out["study/results/_score_audit.json"])
    buf = io.StringIO()
    table = csv.writer(buf, lineterminator="\n")
    table.writerow(["model", "run_id", "dataset", "sample", "n_jets", *METRICS])
    for key, (run_id, _, _) in COHORT.items():
        r = audit["runs"][run_id]
        for group in ("full", "filtered"):
            table.writerow(
                [key, run_id, r["dataset"], group, r[f"{group}_n"], *(r[group][k] for k in METRICS)]
            )
    site = json.loads(out["study/site/data.json"])
    table.writerows(qg_rows(site))
    table.writerows(top_sensitivity_rows(site["source_overlap"]))
    out["scores.csv"] = buf.getvalue().encode()
    origin = f"{REPO}/blob/{revision}"
    out["README.md"] = f"""---
pretty_name: Simulated jet tagging reproducibility data
tags:
- collider-physics
- jet-tagging
- reproducibility
configs:
- config_name: scores
  data_files:
  - split: test
    path: scores.csv
---

# Simulated jet tagging · Reproducibility data

The [independent review]({origin}/reports/reviews/independent-2026-12-29.md) distinguishes recalculating metrics on archived scores from reproducing a sample of validation scores on CPU. [Raw model comparisons]({origin}/results/_validation_sample.json) include tolerance failures.

[Study at this revision]({REPO}/tree/{revision}) · [Paper]({origin}/reports/paper.pdf) · [Model collection]({COLLECTION}) · [Independent CPU checks]({origin}/reports/reviews/cpu-audit.md) · [Earlier review]({origin}/reports/reviews/independent-review.md)

Libor “Burny” Burian, Hypercurious Lab. The study compares classifiers for simulated hadronic top versus QCD jets and separately studies light-quark versus gluon tagging. The data are derived measurements. Detector and generator shifts, related events and training variability can change performance.

The [early factorial comparison]({origin}/reports/reviews/early-factorial.md) uses true training labels and a fixed Top validation panel. The [row orders and endpoints]({origin}/results/early_top/README.md) stay out of the test table. Interpret only complete blocks, with seed-level tests conditional on the entire prespecified matrix.

## Reading the files

The viewer exposes [scores.csv](scores.csv), one row per model or control and reported test sample definition. The [frozen score analysis]({origin}/results/_score_audit.json) contains the original evaluations. Full rows include any repeats. Filtered rows remove rounded matches to train and validation and later duplicates, and use calibration fitted on filtered validation. AUC measures ranking, accuracy is a fraction, NLL is mean natural log loss and R50 and R30 are inverse background efficiencies at the stated signal efficiencies. Raw and temperature-scaled NLL use separate columns. Rows on overlapping samples share inputs and cannot be treated as independent measurements. [Definitions and limits]({origin}/reports/standardized-methods-review.md)

The [additional Top checks]({origin}/reports/reviews/top-source-overlap.md) start with the filtered sample. `filtered_truth` also removes later copies of the simulated top four-momentum. `filtered_three` then excludes later matches on the three leading particles and `filtered_lead` adds the leading particle alone. These rows use raw predictions. Their temperature-scaled loss is blank. Shared truth momentum suggests possible event dependence beyond identical inputs. The networks did not receive truth momenta or group flags. Reconstructed constituent momenta are model inputs.

On QG, M4a’s filtered temperature is a separate numerical fit on unchanged validation rows. Use the full Pythia rows for the original comparison with slim. Herwig uses unchanged Pythia temperatures. R50 and R30 derive from each sample’s ROC curve. The separate [fixed-cut analysis]({origin}/reports/reviews/qg-comparison.md) instead reports both passing rates at unchanged Pythia thresholds. [Independent CPU calculations and limits]({origin}/reports/reviews/cpu-metrics.md)

The [QG follow-up]({origin}/reports/reviews/qg-comparison.md) distinguishes a fresh same-width slim classifier on Pythia (`qg_exp`) from a change of evaluation generator (`qg_herwig`). The [evidence guide]({origin}/results/qg_followup/README.md) defines the prediction arrays and retention rule. New test rows appear only after assessment. B5a is a separate historical attempt with the same seed that stopped early. Validation-only checks never enter the test table.

C1a shuffled training labels and failed its original control band. C1b reused M2v2 with permuted inputs. Refer to corrected C1b mass and exclusion results in the score analysis. QG uses a local file split. The original classifier runs have one training seed and repeated test exposure during development. Any later validation-only controls are separate. No formal claim of an architectural gain follows from the ranking.

M2v3 resumed partway through a pass. Neither B1 nor B2 resumed. [The training records]({origin}/reports/reviews/training-records.md) show how validation results compared at the interruption and why equal update budgets did not match training exposure. The per-row visit counts are a reconstruction conditional on the legacy implementation.

[Archived outputs]({origin}/results/frozen/README.md) include simulation labels and logits in dataset order. Compare logits before rounding probabilities to reproduce class decisions. The [numerical checks]({origin}/reports/reviews/score-conventions.md) cover confidence bins, clipping in the historical log loss and the mass histogram counts before and after the score cut. A jet that passes the cut can fall outside the histogram range.

The study directory mirrors the publication, source, environment lock, examples and evidence for this [revision]({REPO}/commit/{revision}). Follow the [reproduction guide]({origin}/docs/reproducibility.md). Model weights remain in the collection. Original input datasets must be obtained separately.

The [verification report]({origin}/reports/reviews/released-weights.md) compares archived scores to inference from pinned releases. The [shuffled-label follow-up]({origin}/reports/reviews/validation-controls.md) reports selected and fixed states separately. Its [source arrays]({origin}/results/controls/README.md) use validation data only for selection and assessment. The training targets are permuted. These diagnostics are excluded from the test leaderboard.

The [precision analysis]({origin}/reports/reviews/precision.md) reports all original and expanded paired intervals. The extended R50 comparison against the wider control has positive bounds in both samples. This does not hold at R30 or against the original-width baseline. The [input checks]({origin}/reports/reviews/input-sensitivity.md) compare rankings at similar mass and multiplicity. The [probe analysis]({origin}/reports/reviews/probe-sensitivity.md) distinguishes historical and FastJet observables.

The [paired readouts]({origin}/reports/reviews/paired-readouts.md) compare frozen representations on the same retained jets for each target. Their intervals measure test sampling uncertainty conditional on the fitted regressions. [Additional diagnostic protocol]({origin}/reports/reviews/paired-diagnostics-plan.md).

## Sources and attribution

Data adapted from [Top Tagging Reference Dataset]({origin}/docs/datasets.md) by Kasieczka, Plehn, Thompson and Russel ([Zenodo](https://doi.org/10.5281/zenodo.2603256)), [Pythia jets](https://doi.org/10.5281/zenodo.3164691) by Komiske, Metodiev and Thaler and [Herwig jets](https://doi.org/10.5281/zenodo.3066475) by Pathak, Komiske, Metodiev and Schwartz under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived quantities include scores, jet summaries, sampled constituents, predictions, observable targets, frozen representations and overlap masks. Consult the respective sources for software, paper and model terms.
""".encode()
    out["source_revision.txt"] = (revision + "\n").encode()
    return out


def matches(obj, data):
    """Hub metadata supplies the content digest for LFS and the Git blob ID otherwise."""
    if obj is None or obj.size != len(data):
        return False
    if obj.lfs is not None:
        return obj.lfs.sha256 == hashlib.sha256(data).hexdigest()
    header = f"blob {len(data)}\0".encode()
    return obj.blob_id == hashlib.sha1(header + data, usedforsecurity=False).hexdigest()


def control_release(payload):
    """Use only the manifest, example responses and tensor hashes committed to Git."""
    from collider_ml.evaluation.controls import CELLS, STEPS, identity

    objects, weights = {}, {}
    for i, (seed, perm) in enumerate(CELLS, 1):
        run = identity(i)
        raw = payload.get(f"study/results/controls/{run}.json")
        if raw is None:
            continue
        r = json.loads(raw)
        cfg = r["config"]
        expected = {f"{run}-selection.npz", f"order-{seed}.npz", f"perm-{perm}.npz"}
        groups = ["selection_examples"]
        if "assessment" in r:
            expected.add(f"{run}-assessment.npz")
            groups.append("assessment_examples")
        if (
            r["cell"] != i
            or r["run_id"] != run
            or cfg["run_id"] != run
            or cfg["seed"] != seed
            or cfg["data"]["control_seed"] != perm
            or not cfg["data"]["shuffle_labels"]
            or not r["selection_examples"]
            or "test_metrics" in r
            or set(r["weights_sha256"]) != set(map(str, STEPS))
            or any(len(value) != 64 for value in r["weights_sha256"].values())
            or set(r["arrays"]) != expected
            or any(len(r.get(group, {}).get(str(s), [])) != 4 for group in groups for s in STEPS)
        ):
            raise ValueError(f"Unverified validation-control record {run}")
        for name, sha in r["arrays"].items():
            if hashlib.sha256(payload["study/results/controls/" + name]).hexdigest() != sha:
                raise ValueError(f"Unverified raw file {name}")
        objects[run + "/record.json"] = raw
        objects[run + "/config.json"] = (json.dumps(cfg, indent=2) + "\n").encode()
        examples = {k: v for k, v in r.items() if k.endswith("_examples")}
        objects[run + "/examples.json"] = (json.dumps(examples, indent=2) + "\n").encode()
        for step in STEPS:
            weights[f"{run}/step-{step}.pt"] = r["weights_sha256"][str(step)]
    if weights:
        objects["README.md"] = payload["study/reports/model-cards/validation-controls.md"]
        objects["source_revision.txt"] = payload["source_revision.txt"]
    return objects, weights


def qg_release(payload):
    """Allow only the previously selected QG state, with examples for the reported phases."""
    import re

    import yaml

    from collider_ml.evaluation.qg_followup import RUN, STEPS, configuration

    prefix = "study/results/qg_followup/"
    fit = payload.get(prefix+"fit.json")
    evaluated = payload.get(prefix+"assessment.json")
    comparison = payload.get(prefix+"comparison.json")
    if (evaluated is None) != (comparison is None) or (evaluated and not fit):
        raise ValueError("Incomplete QG assessment")
    if fit is None:
        return {}, {}
    record = json.loads(fit)
    scores = record["validation_aucs"]
    if (
        record["config"] != configuration() or record["total_steps"] != STEPS[-1]
        or len(scores) != len(STEPS) or len(record["states"]) != len(STEPS)
        or not all(0 <= x <= 1 for x in scores)
        or STEPS[scores.index(max(scores))] != record["best_step"]
        or record["states"][scores.index(max(scores))] != record["selected_state"]
        or not all(re.fullmatch(r"[a-f0-9]{64}", record[k]) for k in ("weights_sha256", "selected_state"))
        or len(record["samples"]) != 8
        or record["trajectory_sha256"] != hashlib.sha256(payload[prefix+"trajectory.npz"]).hexdigest()
    ):
        raise ValueError("Unverified QG selection or trajectory")
    examples = {"validation": record["samples"]}
    cfg = record["config"]
    objects = {
        "fit.json": fit,
        "config.json": (json.dumps(cfg, indent=2)+"\n").encode(),
        "config.yaml": yaml.safe_dump(cfg, sort_keys=False).encode(),
        "README.md": payload[f"study/reports/model-cards/{RUN}.md"],
        "source_revision.txt": payload["source_revision.txt"],
    }
    if evaluated is not None:
        result, paired = json.loads(evaluated), json.loads(comparison)
        if (
            result["config"] != cfg or result["best_step"] != record["best_step"]
            or result["provenance"]["checkpoint_sha256"] != record["checkpoint_sha256"]
            or result["provenance"]["predictions_sha256"] != hashlib.sha256(payload[prefix+"predictions.npz"]).hexdigest()
            or paired["assessment_sha256"] != hashlib.sha256(evaluated).hexdigest()
            or paired["selection_sha256"] != hashlib.sha256(fit).hexdigest()
            or paired["draws_sha256"] != hashlib.sha256(payload[prefix+"draws.npz"]).hexdigest()
            or len(result["samples"]) != 8
        ):
            raise ValueError("Unverified QG assessment or paired comparison")
        examples["test"] = result["samples"]
        objects.update({"assessment.json": evaluated, "comparison.json": comparison})
    objects["examples.json"] = (json.dumps(examples, indent=2)+"\n").encode()
    return objects, {"model_weights.pt": record["weights_sha256"]}


def factorial_release(payload):
    """Preserve each early fit, both multipliers and all examples under its own run ID."""
    import re

    from collider_ml.evaluation.factorial import UPDATES, config, schedule

    prefix = "study/results/early_top/"
    present = {p[len(prefix):] for p in payload if p.startswith(prefix+"cell-")}
    if not present:
        return {}, {}
    total = len(present)//2
    if total > len(schedule()) or present != {
        f"cell-{cell:02d}.{ext}" for cell in range(1, total+1) for ext in ("json", "npz")
    }:
        raise ValueError("Missing or out-of-order early responses")
    objects = {
        "source_revision.txt": payload["source_revision.txt"],
        "README.md": payload["study/reports/model-cards/early-top.md"],
    }
    weights = {}
    inputs_sha = hashlib.sha256(payload[prefix+"inputs.npz"]).hexdigest()
    for cell in range(1, total+1):
        base = prefix+f"cell-{cell:02d}"
        raw = payload[base+".json"]
        item = json.loads(raw)
        cfg = config(cell)
        if (
            item["config"] != cfg or item["step"] != UPDATES or item["cell"] != cell
            or len(item["samples"]) != 8 or item["inputs_sha256"] != inputs_sha
            or item["arrays_sha256"] != hashlib.sha256(payload[base+".npz"]).hexdigest()
            or any(not re.fullmatch("[0-9a-f]{64}", item[k]) for k in ("weights_sha256", "final_state"))
        ):
            raise ValueError("Different training cell, held-out rows or response archive")
        run = cfg["run_id"]+"/"
        objects[run+"config.json"] = (json.dumps(cfg, indent=2)+"\n").encode()
        objects[run+"examples.json"] = (json.dumps(item["samples"], indent=2)+"\n").encode()
        objects[run+"fit.json"] = raw
        weights[run+"model_weights.pt"] = item["weights_sha256"]
    return objects, weights



def checked_state(file, expected, *, expected_state=None):
    """Allow only the digest-bound tensor dictionary. No optimizer or executable objects."""
    import torch

    data = file.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Wrong control weights for {file.name}")
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if (
        not isinstance(state, dict)
        or not state
        or not all(
            isinstance(k, str) and isinstance(v, torch.Tensor) and torch.isfinite(v).all()
            for k, v in state.items()
        )
    ):
        raise ValueError("Invalid tensor-only state")
    if expected_state is not None:
        from collider_ml.training.control_fit import tensor_hash

        if tensor_hash(state) != expected_state:
            raise ValueError("Exported tensors differ from the selected state")
    return data


def ensure_member(api, kind, name, publish):
    """Avoid redundant writes. A successful request alone cannot establish membership."""
    # https://huggingface.co/docs/huggingface_hub/en/guides/collections
    # get_collection includes all items. list_collections can truncate the list.
    def present():
        return any(i.item_type == kind and i.item_id == name for i in api.get_collection(SLUG).items)

    if present():
        return
    if publish:
        # Another publisher may have added the same item since the first read.
        api.add_collection_item(SLUG, item_id=name, item_type=kind, exists_ok=True)
        if present():
            return
    raise ValueError(f"Missing {kind} {name} in the collection")


def sync_model(api, model_id, release, message, publish, *, run="", state=None):
    """Publish immutable weights for all states, then check every model repository entry."""
    from pathlib import Path

    objects, weights = release
    if not weights:
        return
    if not api.repo_exists(model_id, repo_type="model"):
        if not publish:
            raise ValueError(f"Missing model repository {model_id}")
        api.create_repo(model_id, repo_type="model", private=False, exist_ok=False)
    info = api.model_info(model_id, files_metadata=True)
    remote = {f.rfilename: f for f in info.siblings if f.rfilename != ".gitattributes"}
    if (
        info.private
        or (remote and "source_revision.txt" not in remote)
        or remote.keys() - objects.keys() - weights.keys()
    ):
        raise ValueError(f"Unexpected model repository contents or visibility at {model_id}")
    if remote:
        mark = hf_hub_download(model_id, "source_revision.txt", revision=info.sha)
        old = Path(mark).read_text().strip()
        if len(old) != 40 or not all(c in "0123456789abcdef" for c in old):
            raise ValueError("Unexpected model source revision")
        git("merge-base", "--is-ancestor", old, objects["source_revision.txt"].decode().strip())

    def weight_matches(name, sha):
        obj = remote.get(name)
        if obj is None:
            return False
        if obj.lfs is not None:
            return sha == obj.lfs.sha256
        # The Hub can choose regular Git storage for small files.
        path = hf_hub_download(model_id, name, revision=info.sha)
        return hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha

    changes = {p: v for p, v in objects.items() if not matches(remote.get(p), v)}
    for path, digest in weights.items():
        if weight_matches(path, digest):
            continue
        if path in remote or not publish:
            raise ValueError(f"Missing or changed weights {path}")
        from collider_ml.utils import load_project_env

        folder = Path(load_project_env()["CHECKPOINT_DIR"])
        expected = state[path] if isinstance(state, dict) else state
        changes[path] = checked_state(folder / run / path, digest, expected_state=expected)
    if changes and publish:
        operations = [
            CommitOperationAdd(path_in_repo=p, path_or_fileobj=v) for p, v in changes.items()
        ]
        commit = api.create_commit(
            model_id,
            repo_type="model",
            operations=operations,
            parent_commit=info.sha,
            commit_message=message,
        )
        info = api.model_info(model_id, revision=commit.oid, files_metadata=True)
        remote = {f.rfilename: f for f in info.siblings if f.rfilename != ".gitattributes"}
    if (
        remote.keys() != objects.keys() | weights.keys()
        or any(not matches(remote.get(p), obj) for p, obj in objects.items())
        or any(not weight_matches(name, digest) for name, digest in weights.items())
    ):
        raise ValueError(f"Published files in {model_id} do not match the source evidence")
    ensure_member(api, "model", model_id, publish)
    logging.info(
        "Verified %d files at https://huggingface.co/%s/tree/%s", len(remote), model_id, info.sha
    )


def sync(publish):
    """Check all remote files and update changed paths in one parent-bound commit."""
    from collider_ml.evaluation.factorial import WEIGHTS as EARLY
    from collider_ml.evaluation.qg_followup import RUN, WEIGHTS
    from collider_ml.publication.control_reports import MODEL

    sha = git("rev-parse", "HEAD").decode().strip()
    if sha != git("ls-remote", GITHUB, "refs/heads/main").decode().split()[0]:
        raise ValueError("This checkout does not point to the public main revision")
    payload = content(sha)
    api = HfApi()
    qg = qg_release(payload)
    early = factorial_release(payload)
    sync_model(api, MODEL, control_release(payload),
               "Publish the verified validation controls, all training states and examples", publish)
    if qg[1]:
        state = json.loads(qg[0]["fit.json"])["selected_state"]
        sync_model(api, WEIGHTS, qg, "Publish the validation-selected slim QG baseline and verified examples",
                   publish, run=RUN, state=state)
    if early[1]:
        identities = {
            path: json.loads(early[0][path.replace("model_weights.pt", "fit.json")])["final_state"]
            for path in early[1]
        }
        sync_model(api, EARLY, early, "Preserve the early Top weights, training factors and validation examples",
                   publish, state=identities)
    if not api.repo_exists(DATASET, repo_type="dataset"):
        if not publish:
            raise ValueError("No public study mirror")
        api.create_repo(DATASET, repo_type="dataset", private=False, exist_ok=False)
    info = api.dataset_info(DATASET, files_metadata=True)
    remote = {f.rfilename: f for f in info.siblings if f.rfilename != ".gitattributes"}
    if info.private or (remote and "source_revision.txt" not in remote):
        raise ValueError("Unexpected destination or visibility")
    if remote:
        mark = hf_hub_download(
            DATASET, "source_revision.txt", repo_type="dataset", revision=info.sha
        )
        with open(mark, encoding="utf-8") as f:
            old = f.read().strip()
        if len(old) != 40 or not all(c in "0123456789abcdef" for c in old):
            raise ValueError("Unexpected source revision")
        git("merge-base", "--is-ancestor", old, sha)
        if remote.keys() - payload.keys():
            raise ValueError("Unexpected extra files. Resolve before updating the mirror.")
    changes = {p: v for p, v in payload.items() if not matches(remote.get(p), v)}
    if changes and publish:
        operations = [
            CommitOperationAdd(path_in_repo=p, path_or_fileobj=v) for p, v in changes.items()
        ]
        commit = api.create_commit(
            DATASET,
            repo_type="dataset",
            operations=operations,
            parent_commit=info.sha,
            commit_message=f"Mirror the reviewed jet classification study at {sha[:12]}",
        )
        info = api.dataset_info(DATASET, revision=commit.oid, files_metadata=True)
        remote = {f.rfilename: f for f in info.siblings if f.rfilename != ".gitattributes"}
    bad = [p for p, data in payload.items() if not matches(remote.get(p), data)]
    if bad or remote.keys() != payload.keys():
        raise ValueError(f"Unverified mirror paths {bad}")
    ensure_member(api, "dataset", DATASET, publish)
    logging.info(
        "Verified %d files at https://huggingface.co/datasets/%s/tree/%s",
        len(payload),
        DATASET,
        info.sha,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--publish", action="store_true", help="Update the Hub mirror of public main"
    )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    sync(parser.parse_args().publish)
