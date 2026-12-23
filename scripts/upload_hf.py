"""Verify/update only cards for archived releases or atomically publish one new trained model."""

import argparse
import io
import json
import logging
import os
import re
import subprocess
from pathlib import Path

import torch
import yaml
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from collider_ml.evaluation.evidence import digest
from collider_ml.publication.cards import CARDS, DESCRIPTION, receipts
from collider_ml.publication.data import COLLECTION, HUB, REPO, ROOT, load_study
from collider_ml.release import validate_candidate
from collider_ml.utils import load_project_env

SLUG = COLLECTION.split("collections/")[1]


def inventory(info):
    """Compare every non-card Git blob (including the LFS pointer) across revisions."""
    return {f.rfilename: f.blob_id for f in info.siblings if f.rfilename != "README.md"}


def commit(api, repo, parent, files, message):
    """Parent binding prevents lost concurrent edits. The Hub commit is atomic per model.

    https://huggingface.co/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.HfApi.create_commit
    """
    operations = [CommitOperationAdd(path_in_repo=k, path_or_fileobj=v) for k, v in files.items()]
    return api.create_commit(
        repo_id=repo, operations=operations, commit_message=message, parent_commit=parent
    ).oid


def previous_manifest(revision):
    """A second card update must name a reviewed revision in this checkout's history.

    https://git-scm.com/docs/git-merge-base#Documentation/git-merge-base.txt---is-ancestor
    https://git-scm.com/docs/gitrevisions
    """
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Supply the full previous Git source commit")
    subprocess.run(["git", "merge-base", "--is-ancestor", revision, "HEAD"], cwd=ROOT, check=True)
    spec = f"{revision}:reports/model-cards/manifest.json"
    return json.loads(subprocess.check_output(["git", "show", spec], cwd=ROOT))


def approved_previous(previous, item, remote):
    """Permit only the exact prior published card for this unchanged release."""
    return previous == {
        "run": item["run"], "weight_revision": item["weight_revision"], "card_sha256": digest(remote),
    }


def verify_cards(api, publish=False, previous_source=None):
    """Compare card bytes, membership and all non-card files with immutable releases."""
    study = load_study()
    expected = receipts(study)
    previous = previous_manifest(previous_source) if previous_source else {}
    collection = api.get_collection(SLUG)
    members = {i.item_id for i in collection.items if i.item_type == "model"}
    if not expected.keys() <= members or collection.private:
        raise ValueError("Check membership and visibility before updating the collection")

    # Check every release and every local card before the first network write.
    plans = []
    for repo, item in expected.items():
        local = CARDS / f"{item['run']}.md"
        if digest(local) != item["card_sha256"]:
            raise ValueError(f"{repo} needs publication regeneration")
        pinned = api.model_info(repo, revision=item["weight_revision"], files_metadata=True)
        head = api.model_info(repo, files_metadata=True)
        if pinned.private or head.private or inventory(pinned) != inventory(head):
            raise ValueError(f"Unverified change in the contents of {repo}")
        remote = Path(hf_hub_download(repo, "README.md", revision=head.sha))
        match = digest(remote) == digest(local)
        known = head.sha == pinned.sha or approved_previous(previous.get(repo), item, remote)
        if not match and (not publish or not known):
            raise ValueError(f"Card differs at {repo}@{head.sha}. Review any intervening changes.")
        plans.append((repo, head, local, match))

    for repo, head, local, match in plans:
        revision = head.sha
        if not match:
            revision = commit(
                api,
                repo,
                head.sha,
                {"README.md": local.read_bytes()},
                "Update method attribution, paired comparisons, provenance and limitations",
            )
        final = api.model_info(repo, revision=revision, files_metadata=True)
        card = Path(hf_hub_download(repo, "README.md", revision=revision))
        if inventory(head) != inventory(final) or card.read_bytes() != local.read_bytes():
            raise ValueError(f"Unexpected commit contents at {repo}@{revision}")
        logging.info("Verified %s%s/commit/%s", HUB, repo, revision)
    if collection.description != DESCRIPTION:
        if not publish:
            raise ValueError("Unexpected collection description")
        api.update_collection_metadata(SLUG, description=DESCRIPTION)
        if api.get_collection(SLUG).description != DESCRIPTION:
            raise ValueError("Hub did not persist the collection description")
    logging.info("Verified %s", COLLECTION)


def upload_run_to_hf(run_id, checkpoint_path, result_path, config_path=None):
    """Upload a *new* scored local binary checkpoint. Existing repositories are never reused."""
    result = json.loads(result_path.read_bytes())
    state = validate_candidate(run_id, checkpoint_path, result)
    cfg = result["config"]
    if config_path and yaml.safe_load(config_path.read_bytes()) != cfg:
        raise ValueError("Supplied recipe differs from the evaluated configuration")
    owner = load_project_env()["HF_OWNER"]
    if owner != SLUG.split("/")[0]:
        raise ValueError("Check the collection owner")
    repo_id = f"{owner}/collider-ml-{run_id.replace('_', '-').lower()}"
    weights = io.BytesIO()
    torch.save(state, weights)
    # Do not silently assign a license to a new release. Preserve the full result.
    text = f"""---
tags:
  - collider-physics
  - jet-tagging
  - pytorch
---

# {run_id}

This is an additional {cfg["dataset"]} run on simulated jets, with seed {result["seed"]}.
The selected checkpoint at step {result["best_step"]} scored {result["test_metrics"]["roc_auc"]:.6f}
ROC AUC on its test sample. This measures ranking for one checkpoint. Training variation
and independent replication have not been evaluated by this upload.

[Study]({REPO}) · [Dataset limitations]({REPO}/blob/main/docs/datasets.md) ·
[Training recipe](config.yaml) · [Evaluation](metrics.json) · [Predictions](example_outputs.json)
"""
    files = {
        "model_weights.pt": weights.getvalue(),
        "README.md": text.encode(),
        "config.yaml": yaml.safe_dump(cfg).encode(),
        "metrics.json": result_path.read_bytes(),
        "example_outputs.json": json.dumps(result["samples"], allow_nan=False).encode(),
    }
    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    api.create_repo(repo_id, repo_type="model", exist_ok=False, private=False)
    sha = commit(
        api,
        repo_id,
        api.model_info(repo_id).sha,
        files,
        "Publish selected weights, evaluation and examples",
    )
    for filename, body in files.items():
        if Path(hf_hub_download(repo_id, filename, revision=sha)).read_bytes() != body:
            raise ValueError(f"Upload mismatch for {filename}")
    api.add_collection_item(
        collection_slug=SLUG, item_id=repo_id, item_type="model", exists_ok=True
    )
    return f"{HUB}{repo_id}/tree/{sha}"


def main():
    """Verification is read-only. Publishing requires an explicit option or a new run."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--cards-only", action="store_true", help="Update the seven original model cards"
    )
    mode.add_argument("--verify-cards", action="store_true")
    parser.add_argument("--previous-source", help="Reviewed Git commit of the previous live cards")
    mode.add_argument("--run-id")
    parser.add_argument("--checkpoint", type=Path, help="Trusted local training checkpoint only")
    parser.add_argument("--result", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    if args.previous_source and not args.cards_only:
        parser.error("--previous-source applies to --cards-only")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.run_id:
        if not args.checkpoint or not args.result:
            parser.error("--run-id requires --checkpoint and --result")
        url = upload_run_to_hf(args.run_id, args.checkpoint, args.result, args.config)
        logging.info("Verified %s", url)
    else:
        verify_cards(HfApi(), publish=args.cards_only, previous_source=args.previous_source)


if __name__ == "__main__":
    main()
