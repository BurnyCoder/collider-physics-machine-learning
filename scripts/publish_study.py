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


def content(revision):
    """Materialize an allowlisted Git tree and one machine-readable measurements table."""
    out = {}
    with zipfile.ZipFile(io.BytesIO(git("archive", "--format=zip", revision))) as tree:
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

[Study at this revision]({REPO}/tree/{revision}) · [Paper]({origin}/reports/paper.pdf) · [Model collection]({COLLECTION}) · [Independent review]({origin}/reports/reviews/independent-review.md)

Libor “Burny” Burian, Hypercurious Lab. The study compares classifiers for simulated hadronic top versus QCD jets and separately reports a light-quark versus gluon run. The data are derived measurements. Detector and generator shifts, related events and training variability can change performance.

## Reading the files

The viewer exposes [scores.csv](scores.csv), one row per model or control and test sample definition. The source of all rows is the [frozen score analysis]({origin}/results/_score_audit.json). Full rows include repeats. Filtered rows remove rounded matches to train and validation and later duplicates, and use calibration fitted on filtered validation. AUC measures ranking, accuracy is a fraction, NLL is mean natural log loss and R50 and R30 are inverse background efficiencies at the stated signal efficiencies. Raw and temperature-scaled NLL use separate columns. The samples share inputs and must not be treated as independent measurements. [Definitions and limits]({origin}/reports/standardized-methods-review.md)

C1a shuffled training labels and failed its original control band. C1b reused M2v2 with permuted inputs. Refer to corrected C1b mass and exclusion results in the score analysis. QG uses a local file split. The original classifier runs have one training seed and repeated test exposure during development. Any later validation-only controls are separate. No formal claim of an architectural gain follows from the ranking.

[Archived outputs]({origin}/results/frozen/README.md) include simulation labels and logits in dataset order. The study directory mirrors the publication, source, environment lock, examples and evidence for this [revision]({REPO}/commit/{revision}). Follow the [reproduction guide]({origin}/docs/reproducibility.md). Model weights remain in the collection. Original input datasets must be obtained separately.

## Sources and attribution

Data adapted from [Top Tagging Reference Dataset]({origin}/docs/datasets.md) by Kasieczka, Plehn, Thompson and Russel ([Zenodo](https://doi.org/10.5281/zenodo.2603256)) and [quark–gluon jets](https://doi.org/10.5281/zenodo.3164691) by Komiske, Metodiev and Thaler under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived quantities include scores, jet summaries, sampled constituents, predictions and overlap masks. Consult the respective sources for software, paper and model terms.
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


def sync(publish):
    """Check all remote files and update changed paths in one parent-bound commit."""
    sha = git("rev-parse", "HEAD").decode().strip()
    if sha != git("ls-remote", GITHUB, "refs/heads/main").decode().split()[0]:
        raise ValueError("This checkout does not point to the public main revision")
    payload = content(sha)
    api = HfApi()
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
    if publish:
        api.add_collection_item(SLUG, item_id=DATASET, item_type="dataset", exists_ok=True)
    if not any(
        i.item_type == "dataset" and i.item_id == DATASET for i in api.get_collection(SLUG).items
    ):
        raise ValueError("Study missing from the collection")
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
