"""Abstracted top-level research pipeline orchestrating data, models, training, evaluation, and diagnostics.

Global context:
    Provides one clean, readable entry module calling modular subpackage phases:
      1. `prepare_data_phase`: Loads canonical `.csr.h5` (or deterministic synthetic) splits,
         screens a prefix for overlaps and constructs dynamic batch-local DataLoaders.
      2. `build_model_phase`: Instantiates Track-1 extensions, local baselines, or Track-2
         OmniLearned hybrids from YAML config.
      3. `train_phase`: Runs atomic resumable training with live telemetry & val-only checkpointing.
      4. `evaluate_and_diagnose_phase`: Fits val temperature scaling, scores a frozen
         checkpoint on `test`, computes marginal bootstrap CIs, runs final-layer `h_s`
         Ridge probes, Lorentz-boost sweeps, and the three-part QCD mass-sculpting audit.
      5. `run_experiment`: End-to-end orchestrator writing atomic `results/<run_id>.json`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Subset

from collider_ml.data.datasets import (
    CSRJetDataset,
    JetCollator,
    LengthSortedBatchSampler,
    ThreadedPrefetchLoader,
    WithinMacroBatchLengthSampler,
    build_synthetic_top_dataset,
    compute_jet_fingerprints,
    find_train_test_duplicate_mask,
)
from collider_ml.data.download import (
    download_omnilearned_checkpoint,
    prepare_jetclass_10m_dataset,
    prepare_qg_exp_dataset,
    prepare_top_dataset,
)
from collider_ml.data.lorentz import apply_lorentz_transform, random_lorentz_transform
from collider_ml.evaluation.diagnostics import (
    compute_mass_sculpting_audit,
    probe_targets,
    run_linear_probes,
)
from collider_ml.evaluation.evidence import check_indices, digest
from collider_ml.evaluation.metrics import (
    JETCLASS_CLASSES,
    compute_binary_metrics,
    compute_multiclass_metrics,
    fit_temperature_scaling,
    logits_to_log_odds_np,
    stratified_bootstrap_binary,
)
from collider_ml.models.baselines import (
    PFNBaseline,
    UpstreamLGATrSlimWrapper,
    UpstreamLLoCaWrapper,
    UpstreamParTWrapper,
)
from collider_ml.models.coupled_slim import ExtendedLGATrSlim, apply_training_factors
from collider_ml.models.omnilearned_wrapper import OmniLearnedHybrid
from collider_ml.training.cuda_graphs import BucketedCUDAGraphEvalRunner, model_supports_cuda_graphs
from collider_ml.training.losses import CompositeJetLoss
from collider_ml.training.optimizers import build_optimizer
from collider_ml.training.trainer import (
    TrainConfig,
    evaluate_loader,
    train_model,
)
from collider_ml.utils import atomic_write_json, load_project_env, seed_everything, setup_logger


def resolve_run_id(config: dict, overrides: dict) -> str:
    """A seed override must not silently resume the original seed's state."""
    run = str(config["run_id"])
    if "run_id" in overrides:
        run = str(overrides["run_id"])
    elif "seed" in overrides and overrides["seed"] != config.get("seed", 42):
        run = re.sub(r"_s\d+$", "", run) + f"_s{int(overrides['seed'])}"
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run):
        raise ValueError("Expected a single run name")
    return run


def resolve_checkpoint(default: Path, override: str | Path | None) -> Path:
    """An explicit evaluation path wins even when the default best.pt exists."""
    selected = Path(override) if override is not None else default
    if not selected.is_file():
        raise FileNotFoundError(f"Missing evaluation checkpoint: {selected}")
    return selected


def _panel_digest(ds: CSRJetDataset) -> str:
    """Bind future paired comparisons to ordered inputs, labels, cap and permutations."""
    h = hashlib.sha256(str(ds.max_constituents).encode())
    if ds.p4_flat is None:
        h.update(digest(ds._h5_path).encode())
    for array in (ds.offsets, ds.p4_flat, ds.extra_flat, ds.labels, ds.feature_perm):
        if array is not None:
            h.update(str((array.shape, array.dtype)).encode())
            h.update(np.ascontiguousarray(array))
    return h.hexdigest()


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load YAML experiment specification from disk."""
    with Path(path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping in YAML config {path}")
    return cfg


def training_identity(cfg: dict, data: dict) -> str:
    """Bind a new real training trajectory to the recipe and ordered train/val inputs."""
    settings = {key: cfg.get(key) for key in ("dataset", "seed", "data", "model", "optimizer", "loss", "training")}
    if "factorial" in cfg:
        settings["factorial"] = cfg["factorial"]
    material = {
        "settings": settings,
        "train": _panel_digest(data["train_ds"]),
        "val": _panel_digest(data["val_ds"]),
    }
    return hashlib.sha256(json.dumps(material, sort_keys=True, allow_nan=False).encode()).hexdigest()


def evaluation_source(cfg: dict) -> dict:
    """Resolve the only two planned transformations of a different run's frozen weights."""
    permuted = cfg["data"].get("shuffle_test_features")
    recipe = cfg.get("evaluation_source")
    if not (recipe or permuted):
        return cfg
    if permuted:
        if recipe:
            raise ValueError("The archived permutation has a fixed M2v2 source")
        # C1b predates evaluation_source. Keep its published YAML intact.
        recipe = "t1_m2_c2_top_muon.yaml"
    if not re.fullmatch(r"[a-zA-Z0-9_-]+\.yaml", recipe):
        raise ValueError("Expected a source recipe from configs")
    source = load_yaml_config(Path(__file__).resolve().parents[2] / "configs" / recipe)
    model, data = cfg["model"].copy(), cfg["data"].copy()
    if permuted:
        data.pop("shuffle_test_features")
        data.pop("control_seed", None)
        if model.get("pair_smooth_floors") is False:
            model.pop("pair_smooth_floors")
    else:
        if not model.get("use_tta") or source["model"].get("use_tta"):
            raise ValueError("Expected reflection averaging of an unaugmented source")
        model["use_tta"] = False
    if (
        source["dataset"] != cfg["dataset"]
        or source["seed"] != cfg["seed"]
        or source["model"] != model
        or source["data"] != data
        or any(source["training"].get(k) != v for k, v in cfg["training"].items())
        or (not permuted and any(source[k] != cfg[k] for k in ("optimizer", "loss")))
    ):
        raise ValueError("Evaluation inputs, training or architecture differ from the frozen source")
    return source


def check_frozen_selection(state: dict, source: dict, data: dict, sha256: str) -> None:
    """Reject a wrong source, unselected latest state, or an unverified legacy checkpoint."""
    run = source["run_id"]
    step = state.get("global_step")
    if state.get("run_id") != run or not isinstance(step, int) or step < 1:
        raise ValueError("Missing or mismatched training identity")
    if "best_step" in state or "recipe_sha256" in state:
        if step != state.get("best_step"):
            raise ValueError("Evaluation requires the validation-selected training step")
        if source["dataset"] != "synthetic_top" and state.get("recipe_sha256") != training_identity(source, data):
            raise ValueError("Training settings or ordered training/validation data differ")
        return
    # Historical training files have no bound recipe. Allow only the specific bytes
    # checked by scripts/audit_provenance.py against the selected logs and release.
    results = Path(__file__).resolve().parents[2] / "results"
    row = json.loads((results / "_provenance.json").read_bytes()).get(run, {})
    if (
        not row.get("release")
        or row.get("best_checkpoint_sha256") != sha256
        or row["best_step"] != step
        or json.loads((results / f"{run}.json").read_bytes())["config"] != source
    ):
        raise ValueError("Unverified legacy checkpoint or mismatched recipe")


def prepare_data_phase(
    cfg: dict[str, Any],
    env: dict[str, str],
    logger: logging.Logger,
    *,
    fit_only: bool = False,
) -> dict[str, Any]:
    """Build loaders for the full pipeline or an isolated fit on prepared train/val files.

    The complete overlap audit runs independently, before the fit. In fit-only
    mode even a missing file cannot cause a test download or access.
    """
    ds_name = cfg.get("dataset", "top").lower()
    data_cfg = cfg.get("data", {})
    max_const = int(data_cfg.get("max_constituents", 128))
    max_train = data_cfg.get("max_train_jets")
    max_val = data_cfg.get("max_val_jets")
    max_test = data_cfg.get("max_test_jets")
    shuffle_labels = bool(data_cfg.get("shuffle_labels", False))
    shuffle_features = bool(data_cfg.get("shuffle_features", False))
    shuffle_test_features = bool(data_cfg.get("shuffle_test_features", False))
    control_seed = int(data_cfg.get("control_seed", 1337))

    if ds_name == "synthetic_top":
        n_tr = int(max_train or 512)
        n_va = int(max_val or 256)
        n_te = int(max_test or 256)
        train_ds = build_synthetic_top_dataset(n_jets=n_tr, seed=101, max_constituents=min(max_const, 48))
        val_ds = build_synthetic_top_dataset(n_jets=n_va, seed=202, max_constituents=min(max_const, 48))
        test_ds = None if fit_only else build_synthetic_top_dataset(
            n_jets=n_te, seed=303, max_constituents=min(max_const, 48)
        )
        if shuffle_labels or shuffle_features:
            train_ds = CSRJetDataset(
                train_ds.offsets,
                train_ds.p4_flat,
                train_ds.labels,
                train_ds.extra_flat,
                max_constituents=max_const,
                shuffle_labels=shuffle_labels,
                shuffle_features=shuffle_features,
                control_seed=control_seed,
            )
        num_classes = 2
        class_names: tuple[str, ...] = ("QCD", "Top")
    else:
        data_dir = env["DATA_DIR"]
        if ds_name == "top":
            prepare = prepare_top_dataset
            num_classes = 2
            class_names = ("QCD", "Top")
        elif ds_name == "qg_exp":
            prepare = prepare_qg_exp_dataset
            num_classes = 2
            class_names = ("Gluon", "Quark")
        elif ds_name == "jetclass_10m":
            prepare = prepare_jetclass_10m_dataset
            num_classes = 10
            class_names = JETCLASS_CLASSES
        else:
            raise ValueError(f"Unknown dataset '{ds_name}'")

        if fit_only:
            paths = {s: Path(data_dir) / ds_name / "csr" / (s + ".csr.h5") for s in ("train", "val")}
        else:
            paths = prepare(data_dir)
        train_ds = CSRJetDataset.from_csr_h5(
            paths["train"],
            max_jets=max_train,
            max_constituents=max_const,
            shuffle_labels=shuffle_labels,
            shuffle_features=shuffle_features,
            control_seed=control_seed,
        )
        val_ds = CSRJetDataset.from_csr_h5(paths["val"], max_jets=max_val, max_constituents=max_const)
        test_ds = None if fit_only else CSRJetDataset.from_csr_h5(
            paths["test"],
            max_jets=max_test,
            max_constituents=max_const,
            shuffle_features=shuffle_test_features,
            control_seed=control_seed,
        )

    # Prefix screen only. The full audit is in scripts/audit_splits.py.
    if test_ds is not None and train_ds.p4_flat is not None and test_ds.p4_flat is not None:
        tr_fp = compute_jet_fingerprints(train_ds.offsets, train_ds.p4_flat, max_jets=5_000)
        te_fp = compute_jet_fingerprints(test_ds.offsets, test_ds.p4_flat, max_jets=5_000)
        overlap = len(tr_fp & te_fp)
    else:
        overlap = -1
    logger.info(
        "Prepared dataset '%s' | train=%d, val=%d, test=%s | extra_dim=%d | "
        "train_test_prefix_matches(first 5000 per split, -1 if omitted)=%d",
        ds_name,
        len(train_ds),
        len(val_ds),
        "omitted" if test_ds is None else len(test_ds),
        train_ds.extra_scalar_dim,
        overlap,
    )

    model_type = cfg.get("model", {}).get("type", "extended_lgatr_slim").lower()
    needs_det = model_type in ("part", "pfn", "omnilearned")
    include_spurions = bool(data_cfg.get("include_spurions", True))
    aux_scalars = str(data_cfg.get("auxiliary_scalars", "none"))
    default_pad_mult = 8 if model_type in ("extended_lgatr_slim", "lgatr_slim") else 1
    pad_mult = int(data_cfg.get("pad_to_multiple_of", default_pad_mult))
    collator = JetCollator(
        include_spurions=include_spurions,
        auxiliary_scalars=aux_scalars,
        include_detector_features=needs_det,
        pad_to_multiple_of=pad_mult,
    )

    tcfg = cfg.get("training", {})
    lcfg = cfg.get("loss", {})
    batch_size = int(tcfg.get("batch_size", 32))
    grad_accum = int(tcfg.get("grad_accum_steps", 4))
    eval_bs = int(tcfg.get("eval_batch_size", max(batch_size, 64)))
    max_val_batches = tcfg.get("max_val_batches")
    num_workers = int(data_cfg.get("num_workers", 0))
    pin = torch.cuda.is_available()

    # Preserve optimizer-batch membership. Pairwise losses depend on within-batch grouping.
    pauc_w = float(lcfg.get("pauc_weight", 0.0))
    use_within_sort = bool(data_cfg.get("within_macrobatch_sort", pauc_w <= 0.0 and grad_accum > 1))
    use_sorted_eval = bool(data_cfg.get("length_sorted_eval", True))
    prefetch_count = int(data_cfg.get("prefetch_batches", 4 if (pin and num_workers == 0) else 0))

    if use_within_sort and len(train_ds) >= batch_size * grad_accum:
        train_batch_sampler = WithinMacroBatchLengthSampler(
            lengths=train_ds.jet_lengths(),
            micro_batch_size=batch_size,
            grad_accum_steps=grad_accum,
            drop_last=True,
        )
        raw_train_loader: Any = DataLoader(
            train_ds,
            batch_sampler=train_batch_sampler,
            num_workers=num_workers,
            pin_memory=pin,
            collate_fn=collator,
        )
    else:
        raw_train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=len(train_ds) >= batch_size,
            num_workers=num_workers,
            pin_memory=pin,
            collate_fn=collator,
        )

    if use_sorted_eval:
        val_sampler = LengthSortedBatchSampler(val_ds.jet_lengths(), batch_size=eval_bs)
        raw_val_loader: Any = DataLoader(
            val_ds,
            batch_sampler=val_sampler,
            num_workers=num_workers,
            pin_memory=pin,
            collate_fn=collator,
        )
        raw_test_loader: Any = None if test_ds is None else DataLoader(
            test_ds,
            batch_sampler=LengthSortedBatchSampler(test_ds.jet_lengths(), batch_size=eval_bs),
            num_workers=num_workers,
            pin_memory=pin,
            collate_fn=collator,
        )
        if max_val_batches is not None:
            # Select the validation prefix before sorting it into length buckets.
            val_sub_sampler = LengthSortedBatchSampler(
                val_ds.jet_lengths(),
                batch_size=eval_bs,
                max_items=int(max_val_batches) * eval_bs,
            )
            raw_val_train_loader: Any = DataLoader(
                val_ds,
                batch_sampler=val_sub_sampler,
                num_workers=num_workers,
                pin_memory=pin,
                collate_fn=collator,
            )
        else:
            raw_val_train_loader = raw_val_loader
    else:
        raw_val_loader = DataLoader(
            val_ds,
            batch_size=eval_bs,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
            collate_fn=collator,
        )
        raw_test_loader = None if test_ds is None else DataLoader(
            test_ds,
            batch_size=eval_bs,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
            collate_fn=collator,
        )
        raw_val_train_loader = raw_val_loader

    # Deterministic canonical prefix. Its representativeness is not guaranteed.
    boost_loader = None if test_ds is None else DataLoader(
        Subset(test_ds, list(range(min(len(test_ds), 1024)))),
        batch_size=min(eval_bs, 64),
        shuffle=False,
        num_workers=0,
        pin_memory=pin,
        collate_fn=collator,
    )

    if prefetch_count > 0:
        train_loader: Any = ThreadedPrefetchLoader(raw_train_loader, prefetch_count=prefetch_count)
        val_loader: Any = ThreadedPrefetchLoader(raw_val_loader, prefetch_count=prefetch_count)
        val_train_loader: Any = (
            val_loader
            if raw_val_train_loader is raw_val_loader
            else ThreadedPrefetchLoader(raw_val_train_loader, prefetch_count=prefetch_count)
        )
        test_loader: Any = None if raw_test_loader is None else ThreadedPrefetchLoader(
            raw_test_loader, prefetch_count=prefetch_count
        )
    else:
        train_loader = raw_train_loader
        val_loader = raw_val_loader
        val_train_loader = raw_val_train_loader
        test_loader = raw_test_loader

    logger.info(
        "Loader config | within_macrobatch_sort=%s | length_sorted_eval=%s | pad_mult=%d | prefetch=%d",
        use_within_sort,
        use_sorted_eval,
        pad_mult,
        prefetch_count,
    )

    # Calculate exact scalar channel dimension handed into Lorentz models
    type_dim = 4 if include_spurions else 1
    aux_dim = 7 if aux_scalars == "all" else 0
    in_s_channels = type_dim + train_ds.extra_scalar_dim + aux_dim

    return {
        "train_ds": train_ds,
        "val_ds": val_ds,
        "test_ds": test_ds,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "val_train_loader": val_train_loader,
        "test_loader": test_loader,
        "boost_loader": boost_loader,
        "num_classes": num_classes,
        "class_names": class_names,
        "in_s_channels": in_s_channels,
        "det_in_dim": 7 + train_ds.extra_scalar_dim,
        "overlap_audit": overlap,
    }


def build_model_phase(
    cfg: dict[str, Any],
    data_bundle: dict[str, Any],
    env: dict[str, str],
    logger: logging.Logger,
) -> nn.Module:
    """Construct the Track-1 extension, local baseline or Track-2 OmniLearned wrapper."""
    mcfg = dict(cfg.get("model", {}))
    mtype = mcfg.pop("type", "extended_lgatr_slim").lower()
    num_classes = int(data_bundle["num_classes"])
    in_s = int(data_bundle["in_s_channels"])
    det_dim = int(data_bundle["det_in_dim"])
    ds_name = cfg.get("dataset", "top").lower()

    if mtype == "extended_lgatr_slim":
        model: nn.Module = ExtendedLGATrSlim(in_s_channels=in_s, out_channels=num_classes, **mcfg)
    elif mtype == "lgatr_slim":
        model = UpstreamLGATrSlimWrapper(in_s_channels=in_s, out_channels=num_classes, **mcfg)
    elif mtype == "lloca":
        model = UpstreamLLoCaWrapper(in_s_channels=in_s, out_channels=num_classes, **mcfg)
    elif mtype == "part":
        model = UpstreamParTWrapper(input_dim=det_dim, num_classes=num_classes, **mcfg)
    elif mtype == "pfn":
        model = PFNBaseline(input_dim=det_dim, num_classes=num_classes, **mcfg)
    elif mtype == "omnilearned":
        size = mcfg.pop("size", "small")
        use_pretrained = bool(mcfg.pop("load_pretrained", True))
        pretrained_path = mcfg.pop("pretrained_path", None)
        if use_pretrained and pretrained_path is None:
            short = {"small": "s", "medium": "m", "large": "l"}[size]
            pretrained_path = download_omnilearned_checkpoint(env["PRETRAINED_DIR"], size=short)
        model = OmniLearnedHybrid(
            size=size,
            num_classes=num_classes,
            dataset=ds_name,
            pretrained_path=pretrained_path if use_pretrained else None,
            equiv_in_s_channels=in_s,
            **mcfg,
        )
    else:
        raise ValueError(f"Unknown model type '{mtype}'")

    if "factorial" in cfg:
        apply_training_factors(model, **cfg["factorial"])
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Built model '%s' | total_params=%d | trainable_params=%d", mtype, n_params, n_train)
    return model


@torch.no_grad()
def run_lorentz_boost_sweep(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    gammas: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0, 5.0),
    max_batches: int = 16,
    joint_spurions: bool = True,
    keep_logits: list[np.ndarray] | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate counterfactual pure Lorentz-boost sweep across gamma in {1, 1.5, 2, 3, 5} (M8).

    Uses exact identity at gamma=1.0, pure boosts (`include_rotation=False`) for gamma > 1.0,
    and reports preregistered relative logit invariance error `|l(Lambda x) - l(x)| / (|l(x)| + 1e-8)`.
    """
    if getattr(model, "expects_batch_dict", False):
        return {}
    model.eval()
    sweep: dict[str, dict[str, float]] = {}
    ref_logits: np.ndarray | None = None
    for g in gammas:
        gen = torch.Generator(device="cpu").manual_seed(int(1000 + round(g * 100)))
        logits_all: list[np.ndarray] = []
        targets_all: list[np.ndarray] = []
        for b_idx, batch in enumerate(loader):
            if b_idx >= max_batches:
                break
            if keep_logits is not None:
                # The archived diagnostic uses the unsorted canonical test prefix.
                start = sum(map(len, targets_all))
                np.testing.assert_array_equal(batch["indices"].numpy(), np.arange(start, start+len(batch["labels"])))
            p4 = batch["fourmomenta"].clone()
            if g > 1.0 + 1e-9:
                lam = random_lorentz_transform(
                    (p4.shape[0],),
                    gamma=g,
                    include_rotation=False,
                    device="cpu",
                    dtype=torch.float64,
                    generator=gen,
                )
                if joint_spurions:
                    p4 = apply_lorentz_transform(p4, lam)
                else:
                    # Boost ONLY real constituents while keeping beam/time spurions fixed in lab frame
                    p4_boosted = apply_lorentz_transform(p4, lam)
                    p4 = torch.where(batch["is_spurion"].unsqueeze(-1), p4, p4_boosted)
            lg = model(
                fourmomenta=p4.to(device),
                scalars=batch["scalars"].to(device),
                mask=batch["mask"].to(device),
                is_spurion=batch["is_spurion"].to(device),
            )
            logits_all.append(lg.detach().float().cpu().numpy())
            targets_all.append(batch["labels"].numpy())
        y_np = np.concatenate(targets_all, axis=0)
        l_np = np.concatenate(logits_all, axis=0)
        if keep_logits is not None:
            keep_logits.append(l_np)
        if ref_logits is None:
            ref_logits = l_np
        rel_err = np.abs(l_np - ref_logits) / (np.abs(ref_logits) + 1e-8)
        entry: dict[str, float] = {
            "rel_logit_err_mean": float(np.mean(rel_err)),
            "rel_logit_err_max": float(np.max(rel_err)),
        }
        if l_np.ndim == 1 or l_np.shape[-1] <= 2:
            # Gauge-invariant binary log-odds and probability drift (immune to 2-logit shift gauge)
            z_cur = logits_to_log_odds_np(l_np)
            z_ref = logits_to_log_odds_np(ref_logits)
            abs_z = np.abs(z_cur - z_ref)
            p_cur = 1.0 / (1.0 + np.exp(-np.clip(z_cur, -60.0, 60.0)))
            p_ref = 1.0 / (1.0 + np.exp(-np.clip(z_ref, -60.0, 60.0)))
            abs_p = np.abs(p_cur - p_ref)
            flips = int(np.sum((z_cur >= 0.0) != (z_ref >= 0.0)))
            m = compute_binary_metrics(y_np, l_np)
            entry.update(
                {
                    "n_jets": int(len(y_np)),
                    "decision_flips": flips,
                    "abs_log_odds_err_mean": float(np.mean(abs_z)),
                    "abs_log_odds_err_p99": float(np.percentile(abs_z, 99.0)),
                    "abs_log_odds_err_max": float(np.max(abs_z)),
                    "abs_prob_err_mean": float(np.mean(abs_p)),
                    "abs_prob_err_max": float(np.max(abs_p)),
                    "roc_auc": m["roc_auc"],
                    "accuracy": m["accuracy"],
                    "r50": m["r50"],
                }
            )
        else:
            m = compute_multiclass_metrics(y_np, l_np)
            entry.update({"macro_ovo_auc": m["macro_ovo_auc"], "accuracy": m["accuracy"]})
        sweep[f"gamma_{g:.1f}"] = entry
    return sweep


def _extract_jet_mass_array(ds: CSRJetDataset) -> np.ndarray:
    """Fast invariant mass `m_J` over all jets in a RAM or lazy-HDF5 CSRJetDataset."""
    n = len(ds)
    masses = np.zeros(n, dtype=np.float64)
    for i in range(n):
        p4 = ds.get_p4_slice(i).astype(np.float64)
        tot = p4.sum(axis=0)
        m2 = max(tot[0] * tot[0] - (tot[1] ** 2 + tot[2] ** 2 + tot[3] ** 2), 0.0)
        masses[i] = float(np.sqrt(m2))
    return masses


def evaluate_and_diagnose_phase(
    model: nn.Module,
    checkpoint_path: str | Path | None,
    data_bundle: dict[str, Any],
    cfg: dict[str, Any],
    logger: logging.Logger,
    train_summary: dict[str, Any] | None = None,
    checkpoint_dir: str | Path | None = None,
    diagnostics: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Phase 4: Evaluate frozen `best.pt` on `val` (for T-scaling) & once on `test` + diagnostics."""
    tcfg = cfg.get("training", {})
    ecfg = cfg.get("evaluation", {})
    device_str = str(tcfg.get("device", "cuda"))
    device = torch.device(device_str if torch.cuda.is_available() or device_str == "cpu" else "cpu")
    use_amp = bool(tcfg.get("use_amp", False))
    amp_dtype = torch.bfloat16 if str(tcfg.get("amp_dtype", "bfloat16")) == "bfloat16" else torch.float16
    num_classes = int(data_bundle["num_classes"])
    class_names = data_bundle["class_names"]

    run_id = cfg["run_id"]
    archive = None
    if bool(ecfg.get("save_predictions", True)):
        root = Path(checkpoint_dir) if checkpoint_dir is not None else Path(cfg.get("checkpoint_dir", "checkpoints"))
        archive = root / run_id / "predictions.npz"
        if archive.exists():
            raise FileExistsError(f"Keep the frozen predictions at {archive}. Use a separate directory for a replay.")
    if checkpoint_path is None or not Path(checkpoint_path).is_file():
        raise FileNotFoundError("A frozen evaluation requires a selected checkpoint")
    logger.info("Loading frozen checkpoint for evaluation: %s", checkpoint_path)
    checkpoint_hash = digest(checkpoint_path)
    source = evaluation_source(cfg)
    # Only trusted local training states contain pickled Python and NumPy RNG state.
    # https://docs.pytorch.org/docs/stable/generated/torch.load.html
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    check_frozen_selection(ckpt, source, data_bundle, checkpoint_hash)
    model.load_state_dict(ckpt["model_state"])
    ckpt_meta = {
        "best_step": int(ckpt["global_step"]),
        "elapsed_sec": float(ckpt["elapsed_sec"]) if ckpt.get("elapsed_sec") is not None else None,
        "hardware": ckpt.get("hardware") if isinstance(ckpt.get("hardware"), dict) else None,
        "best_checkpoint": str(checkpoint_path),
    }
    source_recipe = ckpt.get("recipe_sha256")
    del ckpt
    if device.type == "cuda" and not use_amp:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model.to(device)
    model.eval()

    loss_fn = CompositeJetLoss(num_classes=num_classes, pauc_weight=0.0)
    run_probes = bool(ecfg.get("run_linear_probes", True))
    max_probe = int(ecfg.get("max_probe_jets", 10_000))
    use_eval_graphs = bool(tcfg.get("use_cuda_graphs", device.type == "cuda"))
    eval_bs = int(tcfg.get("eval_batch_size", max(int(tcfg.get("batch_size", 32)), 64)))
    eval_graph_runner = (
        BucketedCUDAGraphEvalRunner(
            model=model,
            batch_size=eval_bs,
            in_s_channels=int(data_bundle["in_s_channels"]),
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        if use_eval_graphs and device.type == "cuda" and model_supports_cuda_graphs(model)
        else None
    )

    # 1. Evaluate on validation split to fit temperature scaling strictly without test leakage
    val_out = evaluate_loader(
        model=model,
        loader=data_bundle["val_loader"],
        loss_fn=loss_fn,
        device=device,
        num_classes=num_classes,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        class_names=class_names,
        collect_features=run_probes,
        max_feature_samples=max_probe,
        eval_graph_runner=eval_graph_runner,
    )
    val_temp = fit_temperature_scaling(val_out["logits"], val_out["targets"])
    logger.info("Fitted validation temperature T=%.4f (strictly val-only)", val_temp)

    # 2. Evaluate frozen model ONCE on held-out test split
    test_out = evaluate_loader(
        model=model,
        loader=data_bundle["test_loader"],
        loss_fn=loss_fn,
        device=device,
        num_classes=num_classes,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        class_names=class_names,
        collect_features=run_probes,
        max_feature_samples=max_probe,
        eval_graph_runner=eval_graph_runner,
    )
    if eval_graph_runner is not None:
        eval_graph_runner.clear()
    # A failed bootstrap or diagnostic must not require another test pass.
    # Check row identity and save the complete ordered outputs first.
    for split, output in (("val", val_out), ("test", test_out)):
        check_indices(output["indices"], len(data_bundle[f"{split}_ds"]))
        np.testing.assert_array_equal(output["targets"], data_bundle[f"{split}_ds"].labels)
    if digest(checkpoint_path) != checkpoint_hash:
        raise ValueError("Selected checkpoint changed during evaluation")
    provenance = {
        "val_panel_sha256": _panel_digest(data_bundle["val_ds"]),
        "test_panel_sha256": _panel_digest(data_bundle["test_ds"]),
        "checkpoint_sha256": checkpoint_hash,
        "source_run_id": source["run_id"],
        "source_recipe_sha256": source_recipe,
    }
    if archive is not None:
        from collider_ml.evaluation.control_records import save_arrays

        save_arrays(
            archive,
            val_logits=val_out["logits"],
            val_targets=val_out["targets"],
            test_logits=test_out["logits"],
            test_targets=test_out["targets"],
            test_indices=test_out["indices"],
            val_indices=val_out["indices"],
            val_temperature=np.asarray(val_temp),
            val_panel_sha256=np.asarray(provenance["val_panel_sha256"]),
            test_panel_sha256=np.asarray(provenance["test_panel_sha256"]),
            checkpoint_sha256=np.asarray(checkpoint_hash),
            run_id=np.asarray(run_id),
        )
        provenance["predictions_sha256"] = digest(archive)
        logger.info("Saved ordered validation and test predictions before diagnostics at %s", archive)

    if num_classes == 2:
        test_metrics = compute_binary_metrics(test_out["targets"], test_out["logits"], temperature=val_temp)
    else:
        test_metrics = compute_multiclass_metrics(
            test_out["targets"], test_out["logits"], class_names=class_names, temperature=val_temp
        )
    test_metrics["loss"] = test_out["metrics"]["loss"]

    # Train-only overlap sensitivity. scripts/audit_splits.py checks all three splits.
    dedup_test_metrics: dict[str, Any] = {}
    full_overlap_count = -1
    if (
        data_bundle["train_ds"].p4_flat is not None
        and data_bundle["test_ds"].p4_flat is not None
        and len(data_bundle["test_ds"]) <= 500_000
    ):
        dup_mask = find_train_test_duplicate_mask(data_bundle["train_ds"], data_bundle["test_ds"])
        full_overlap_count = int(dup_mask.sum())
        if full_overlap_count > 0 and full_overlap_count < len(dup_mask):
            keep = ~dup_mask
            if num_classes == 2:
                dedup_test_metrics = compute_binary_metrics(
                    test_out["targets"][keep], test_out["logits"][keep], temperature=val_temp
                )
            else:
                dedup_test_metrics = compute_multiclass_metrics(
                    test_out["targets"][keep], test_out["logits"][keep], class_names=class_names, temperature=val_temp
                )
            dedup_test_metrics["n_excluded_duplicates"] = full_overlap_count
            dedup_test_metrics["n_evaluated"] = int(keep.sum())
            logger.info(
                "Full train/test duplicate audit: %d/%d duplicate test jets excluded -> dedup R50=%.1f, AUC=%.5f",
                full_overlap_count,
                len(dup_mask),
                dedup_test_metrics.get("r50", 0.0),
                dedup_test_metrics.get("roc_auc", dedup_test_metrics.get("macro_ovo_auc", 0.0)),
            )

    # 3. Stratified bootstrap 95% CIs on test logits
    n_boot = int(ecfg.get("bootstrap_samples", 2000))
    bootstrap_res = (
        stratified_bootstrap_binary(test_out["targets"], test_out["logits"], n_bootstrap=n_boot, seed=42)
        if num_classes == 2 and n_boot > 0
        else {}
    )

    # 4. Three-part QCD mass-sculpting audit (dataset-aware mass window & JSD range; Review Pass 6 C1)
    ds_name_eval = str(cfg.get("dataset", "top")).lower()
    mass_audit: dict[str, Any] = {}
    if num_classes == 2 and bool(ecfg.get("run_mass_audit", True)):
        test_masses = _extract_jet_mass_array(data_bundle["test_ds"])
        if ds_name_eval == "qg_exp":
            mw: tuple[float, float] = (25.0, 55.0)
            jsd_r: tuple[float, float] = (0.0, 140.0)
        else:
            mw = (140.0, 210.0)
            jsd_r = (0.0, 300.0)
        mass_audit = compute_mass_sculpting_audit(
            test_out["targets"],
            test_out["logits"],
            test_masses,
            mass_window=mw,
            jsd_range=jsd_r,
        )

    # 5. Final-layer Ridge linear probes on BOTH full pooled AND pure scalar `h_s` (Review Pass 2 M9)
    probe_results: dict[str, Any] = {}
    probe_results_scalar: dict[str, Any] = {}
    if run_probes and "features" in val_out and "features" in test_out:
        val_ds: CSRJetDataset = data_bundle["val_ds"]
        test_ds: CSRJetDataset = data_bundle["test_ds"]

        jet_r0 = 0.4 if ds_name_eval == "qg_exp" else 0.8
        val_obs = probe_targets(val_ds, max_probe, jet_r0)
        test_obs = probe_targets(test_ds, max_probe, jet_r0)
        if diagnostics is not None:
            for split, result in (("val", val_out), ("test", test_out)):
                diagnostics[split] = result["features"]
                if "scalar_features" in result:
                    diagnostics[split+"_scalar"] = result["scalar_features"]
        probe_results = run_linear_probes(val_out["features"], val_obs, test_out["features"], test_obs)
        if "scalar_features" in val_out and "scalar_features" in test_out:
            probe_results_scalar = run_linear_probes(
                val_out["scalar_features"], val_obs, test_out["scalar_features"], test_obs
            )

    # 6. Finite, deterministic Lorentz boost sweep over a canonical prefix.
    boost_sweep: dict[str, Any] = {}
    if bool(ecfg.get("run_boost_sweep", True)):
        b_loader = data_bundle.get("boost_loader", data_bundle["test_loader"])
        for key, joint in (("joint_spurions", True), ("fixed_lab_spurions", False)):
            raw = [] if diagnostics is not None else None
            boost_sweep[key] = run_lorentz_boost_sweep(
                model, b_loader, device, joint_spurions=joint, keep_logits=raw,
            )
            if diagnostics is not None:
                diagnostics[key] = np.stack(raw)

    result_payload: dict[str, Any] = {
        "run_id": run_id,
        "display_name": cfg.get("display_name", run_id),
        "track": cfg.get("track", "track1"),
        "category": cfg.get("category", "main"),
        "dataset": cfg.get("dataset", "top"),
        "seed": int(cfg.get("seed", 42)),
        "n_params": sum(p.numel() for p in model.parameters()),
        "n_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "val_metrics": val_out["metrics"],
        "test_metrics": test_metrics,
        "test_metrics_dedup": dedup_test_metrics,
        "bootstrap": bootstrap_res,
        "mass_sculpting": mass_audit,
        "linear_probes": probe_results,
        "linear_probes_scalar_only": probe_results_scalar,
        "boost_sweep": boost_sweep,
        "samples": test_out["samples"],
        "overlap_audit": data_bundle["overlap_audit"],
        "overlap_audit_full": full_overlap_count,
        "provenance": provenance,
        "config": cfg,
    }
    if train_summary is not None:
        result_payload["elapsed_sec"] = train_summary.get("elapsed_sec")
        result_payload["hardware"] = train_summary.get("hardware", {})
        result_payload["best_checkpoint"] = train_summary.get("best_checkpoint")
        if ckpt_meta.get("best_step") is not None:
            result_payload["best_step"] = ckpt_meta["best_step"]
    elif ckpt_meta:
        # Preserve provenance metadata when running standalone `eval_only=True` (Review Pass 3 C4)
        if ckpt_meta.get("elapsed_sec") is not None:
            result_payload["elapsed_sec"] = ckpt_meta["elapsed_sec"]
        if ckpt_meta.get("hardware") is not None:
            result_payload["hardware"] = ckpt_meta["hardware"]
        if ckpt_meta.get("best_step") is not None:
            result_payload["best_step"] = ckpt_meta["best_step"]
        result_payload["best_checkpoint"] = ckpt_meta["best_checkpoint"]
    return result_payload


def train_phase(
    cfg: dict[str, Any],
    data_bundle: dict[str, Any],
    model: nn.Module,
    env: dict[str, str],
    logger: logging.Logger,
    resume: bool = True,
    on_validation=None,
) -> dict[str, Any]:
    """Fit the specified model and return a validation selection without test inference.

    A caller may record validation states before checkpointing. The QG follow-up
    supplies only training and validation inputs and saves all prefix logits.
    """
    run_id = cfg["run_id"]
    tcfg_raw = cfg.get("training", {})
    ocfg = cfg.get("optimizer", {})
    lcfg = cfg.get("loss", {})
    ckpt_root = cfg.get("checkpoint_dir", env["CHECKPOINT_DIR"])
    if isinstance(model, OmniLearnedHybrid):
        # Keep validation selection identical across PET2 variants. Apply averaging
        # only after the winning checkpoint has been frozen.
        model.use_tta = False
    optimizer = build_optimizer(
        model,
        name=str(ocfg.get("name", "lion")),
        lr=float(ocfg.get("lr", 3e-5)),
        weight_decay=float(ocfg.get("weight_decay", 2.0)),
        adamw_lr=ocfg.get("adamw_lr"),
        adamw_wd=float(ocfg.get("adamw_wd", 0.01)),
        betas=tuple(ocfg["betas"]) if "betas" in ocfg else None,
        body_lr_factor=float(ocfg.get("body_lr_factor", 1.0)),
    )
    loss_fn = CompositeJetLoss(
        num_classes=int(data_bundle["num_classes"]),
        pauc_weight=float(lcfg.get("pauc_weight", 0.0)),
        pauc_top_q=float(lcfg.get("pauc_top_q", 0.10)),
        pauc_tau=float(lcfg.get("pauc_tau", 0.5)),
        pauc_margin=float(lcfg.get("pauc_margin", 1.0)),
        label_smoothing=float(lcfg.get("label_smoothing", 0.0)),
    )
    bs_train = int(tcfg_raw.get("batch_size", 32))
    bs_eval = int(tcfg_raw.get("eval_batch_size", max(bs_train, 64)))
    dev_str = str(tcfg_raw.get("device", env["DEVICE"]))
    default_cg = (dev_str == "cuda") and torch.cuda.is_available() and (float(lcfg.get("pauc_weight", 0.0)) <= 0.0)
    train_cfg = TrainConfig(
        run_id=run_id,
        recipe_sha256=training_identity(cfg, data_bundle) if cfg["dataset"] != "synthetic_top" else None,
        num_classes=int(data_bundle["num_classes"]),
        batch_size=bs_train,
        eval_batch_size=bs_eval,
        in_s_channels=int(data_bundle["in_s_channels"]),
        max_steps=int(tcfg_raw.get("max_steps", 200_000)),
        schedule_steps=tcfg_raw.get("schedule_steps"),
        warmup_steps=int(tcfg_raw.get("warmup_steps", 5_000)),
        grad_accum_steps=int(tcfg_raw.get("grad_accum_steps", 4)),
        grad_clip_norm=float(tcfg_raw.get("grad_clip_norm", 1.0)),
        use_amp=bool(tcfg_raw.get("use_amp", False)),
        amp_dtype=str(tcfg_raw.get("amp_dtype", "bfloat16")),
        use_cuda_graphs=bool(tcfg_raw.get("use_cuda_graphs", default_cg)),
        val_interval_steps=int(tcfg_raw.get("val_interval_steps", 2_000)),
        log_interval_steps=int(tcfg_raw.get("log_interval_steps", 100)),
        max_val_batches=tcfg_raw.get("max_val_batches"),
        min_lr_ratio=float(tcfg_raw.get("min_lr_ratio", 0.01)),
        class_names=data_bundle["class_names"],
        checkpoint_dir=ckpt_root,
        logs_dir=env["LOGS_DIR"],
        device=dev_str,
    )
    return train_model(
        model=model,
        train_loader=data_bundle["train_loader"],
        val_loader=data_bundle.get("val_train_loader", data_bundle["val_loader"]),
        optimizer=optimizer,
        loss_fn=loss_fn,
        cfg=train_cfg,
        logger=logger,
        resume=resume,
        on_validation=on_validation,
    )


def run_experiment(
    config_path: str | Path,
    eval_only: bool = False,
    resume: bool = True,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Top-level end-to-end experiment wrapper calling all modular phases cleanly."""
    env = load_project_env()
    cfg = load_yaml_config(config_path)
    cfg["run_id"] = resolve_run_id(cfg, overrides or {})
    if overrides:
        cfg.update(overrides)

    if "factorial" in cfg or cfg.get("evaluation", {}).get("validation_only"):
        raise ValueError("Use scripts/audit_factorial.py for the prescribed training order and validation panel")
    if not eval_only and (cfg.get("eval_checkpoint") or cfg.get("evaluation_source") or cfg["data"].get("shuffle_test_features")):
        raise ValueError("Use scripts/evaluate.py for transformations of a frozen checkpoint.")
    source = evaluation_source(cfg)
    run_id = str(cfg["run_id"])
    res_path = Path(env["RESULTS_DIR"]) / f"{run_id}.json"
    ckpt_root = cfg.get("checkpoint_dir", env["CHECKPOINT_DIR"])
    # A crash can leave complete test predictions without a result document.
    # Protect both before a retry can modify the selected training checkpoint.
    for existing in (res_path, Path(ckpt_root) / run_id / "predictions.npz"):
        if existing.exists():
            raise FileExistsError(f"Preserving {existing}. Use a distinct --run-id for an independent replication.")
    seed = int(cfg.get("seed", env["SEED"]))
    seed_everything(seed)

    logger, log_file = setup_logger("collider_ml", log_dir=env["LOGS_DIR"], run_id=run_id)
    logger.info("=== Experiment '%s' | config=%s | seed=%d | log=%s ===", run_id, config_path, seed, log_file)

    # Phase 1: Prepare canonical datasets & loaders
    data_bundle = prepare_data_phase(cfg, env, logger)

    # Phase 2: Build model architecture
    model = build_model_phase(cfg, data_bundle, env, logger)

    train_summary = None
    best_ckpt = Path(ckpt_root) / source["run_id"] / "best.pt"
    if not eval_only:
        train_summary = train_phase(cfg, data_bundle, model, env, logger, resume=resume)
        best_ckpt = Path(train_summary["best_checkpoint"])

    if isinstance(model, OmniLearnedHybrid):
        model.use_tta = bool(cfg["model"].get("use_tta"))
    best_ckpt = resolve_checkpoint(best_ckpt, cfg.get("eval_checkpoint") if eval_only else None)

    # Phase 4: Evaluate & run full physics diagnostics on frozen best checkpoint
    result_payload = evaluate_and_diagnose_phase(
        model=model,
        checkpoint_path=best_ckpt,
        data_bundle=data_bundle,
        cfg=cfg,
        logger=logger,
        train_summary=train_summary,
        checkpoint_dir=ckpt_root,
    )

    # Phase 5: Export atomic single-source-of-truth result JSON
    atomic_write_json(res_path, result_payload)
    tm = result_payload["test_metrics"]
    logger.info(
        "=== Completed '%s' | TEST Acc=%.4f | AUC=%.5f | R50=%.1f | R30=%.1f | saved=%s ===",
        run_id,
        tm.get("accuracy", 0.0),
        tm.get("roc_auc", tm.get("macro_ovo_auc", 0.0)),
        tm.get("r50", 0.0),
        tm.get("r30", 0.0),
        res_path,
    )
    return result_payload
