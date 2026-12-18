"""Upload trained model checkpoints, config, metrics, and example outputs to Hugging Face.

Global context:
    Uploads every trained checkpoint to its own model repository under the configured `HF_OWNER`
    account (`BurnyCoder`), generates a rich Model Card with exact scripted metrics and concrete
    example jet inputs/outputs, and links all repositories into ONE shared Hugging Face
    collection ("Collider Physics ML Hillclimbing").

Usage:
    uv run python scripts/upload_hf.py --run-id t1_m1_top_s42 --checkpoint D:/AI/.../best.pt --result results/t1_m1_top_s42.json
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi

from collider_ml.utils import load_project_env


def build_model_card(repo_id: str, result: dict[str, Any]) -> str:
    """Generate a grounded, zero-hallucination Hugging Face model card from raw `results/*.json`."""
    tm = result.get("test_metrics", {})
    ms = result.get("mass_sculpting", {})
    samples = result.get("samples", [])[:4]

    sample_lines = []
    for s in samples:
        sample_lines.append(
            f"- **Jet #{s.get('index')}**: True=`{s.get('true_name')}`, Pred=`{s.get('pred_name')}` "
            f"(`p={s.get('pred_prob')}`), $m_J={s.get('jet_mass')}$ GeV, $p_T={s.get('jet_pt')}$ GeV, "
            f"$N={s.get('multiplicity')}$ constituents."
        )
    sample_block = "\n".join(sample_lines) if sample_lines else "_No sample predictions recorded._"

    def _fmt(v: Any) -> str:
        return "N/A" if v is None else f"{v:.5f}" if isinstance(v, float) else str(v)

    return f"""---
license: mit
tags:
  - collider-physics
  - high-energy-physics
  - jet-tagging
  - lorentz-equivariant
  - pytorch
---

# {repo_id}

- **Run ID**: `{result.get("run_id")}`
- **Track**: `{result.get("track")}` (`{result.get("category")}`)
- **Dataset**: `{result.get("dataset")}`
- **Parameters**: `{result.get("n_params")}`
- **Author**: Libor "Burny" Burian (Hypercurious Lab)
- **Code & Paper**: [github.com/BurnyCoder/collider-physics-machine-learning](https://github.com/BurnyCoder/collider-physics-machine-learning)

## Evaluation Metrics (Single-Source from `results/{result.get("run_id")}.json`)

| Metric | Value |
|---|---:|
| Accuracy | `{_fmt(tm.get("accuracy"))}` |
| ROC AUC / Macro OvO AUC | `{_fmt(tm.get("roc_auc", tm.get("macro_ovo_auc")))}` |
| $R_{{50}}$ | `{_fmt(tm.get("r50"))}` |
| $R_{{30}}$ | `{_fmt(tm.get("r30"))}` |
| ECE (val temp-scaled) | `{_fmt(tm.get("ece_temp_scaled", tm.get("ece_raw")))}` |
| QCD Mass-Sculpting DCorr | `{_fmt(ms.get("qcd_dcorr"))}` |

## Example Model Inputs & Predictions

{sample_block}
"""


def ensure_collection(api: HfApi, owner: str, title: str) -> str:
    """Find or create the single shared Hugging Face research collection and return its slug."""
    for col in api.list_collections(owner=owner):
        if col.title == title:
            return col.slug
    created = api.create_collection(
        title=title,
        namespace=owner,
        description="Two-track scientific hillclimbing of collider physics jet taggers (Track 1: O(1,3)-equivariant L-GATr-slim extensions; Track 2: pretrained OmniLearned hybrids).",
        private=False,
    )
    return created.slug


def upload_run_to_hf(
    run_id: str,
    checkpoint_path: Path,
    result_path: Path,
    config_path: Path | None = None,
) -> str:
    """Create/update HF model repo, upload weights + metrics + samples, and add to collection."""
    env = load_project_env()
    owner = env["HF_OWNER"]
    col_title = env["HF_COLLECTION_TITLE"]
    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)

    safe_name = run_id.replace("_", "-").lower()
    repo_id = f"{owner}/collider-ml-{safe_name}"
    result = json.loads(result_path.read_text(encoding="utf-8"))

    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)

    # Upload model card, checkpoint, raw metrics JSON, and example outputs JSON
    card_md = build_model_card(repo_id, result)
    api.upload_file(path_or_fileobj=card_md.encode("utf-8"), path_in_repo="README.md", repo_id=repo_id, repo_type="model")
    if checkpoint_path.exists():
        # Export compact weights-only state_dict (excludes optimizer/RNG bloat, Review Pass 2 P9)
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        weights_only = ckpt.get("model_state", ckpt)
        buf = io.BytesIO()
        torch.save(weights_only, buf)
        buf.seek(0)
        api.upload_file(path_or_fileobj=buf, path_in_repo="model_weights.pt", repo_id=repo_id, repo_type="model")
    api.upload_file(path_or_fileobj=str(result_path), path_in_repo="metrics.json", repo_id=repo_id, repo_type="model")
    if result.get("samples"):
        samples_bytes = json.dumps(result["samples"], indent=2).encode("utf-8")
        api.upload_file(path_or_fileobj=samples_bytes, path_in_repo="example_outputs.json", repo_id=repo_id, repo_type="model")
    if config_path and config_path.exists():
        api.upload_file(path_or_fileobj=str(config_path), path_in_repo="config.yaml", repo_id=repo_id, repo_type="model")

    slug = ensure_collection(api, owner=owner, title=col_title)
    api.add_collection_item(collection_slug=slug, item_id=repo_id, item_type="model", exists_ok=True)
    return f"https://huggingface.co/{repo_id}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload trained collider-ml model & outputs to Hugging Face.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    url = upload_run_to_hf(args.run_id, args.checkpoint, args.result, args.config)
    print(f"Uploaded successfully to {url}")


if __name__ == "__main__":
    main()
