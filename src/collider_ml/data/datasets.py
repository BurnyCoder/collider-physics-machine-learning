"""Memory-efficient CSR jet datasets, zero-leakage split verification, and dual-track collators.

Global context:
    Provides one canonical data pipeline for both Track 1 (raw physical 4-momenta for exact
    O(1,3)-equivariant transformers) and Track 2 (detector-frame features for OmniLearned),
    guaranteeing identical jet ordering across every baseline, ablation, and Dual-Paradigm
    Fusion run (`T2-M3`).

    Storing jets in Compressed Sparse Row (CSR) format (`offsets`, flat `p4`, optional flat
    `pid_feats`) reduces Top Tagging (1.21M train jets) from ~9.7 GB dense padded to ~0.95 GB
    in RAM and enables dynamic batch-local padding (`N_max = max_{b in batch} N_b`) for a ~4-7x
    speedup and VRAM reduction on the 8 GB RTX 5070.

References:
    - Kasieczka et al. (2019), Top Tagging Reference Dataset, arXiv:1902.09914 (Zenodo 2603256)
    - Komiske, Metodiev, Thaler (2019), Quark-Gluon Tagging, arXiv:1810.05165 (Zenodo 3164691)
    - Qu, Li, Qian (2022), JetClass Dataset, arXiv:2202.03772 (Zenodo 6619768)
    - Mikuni & Nachman (2025), OmniLearned, arXiv:2510.24066
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from collider_ml.data.lorentz import build_beam_time_spurions

# Five experimentally reconstructible QG_exp particle classes + electric charge
# Strictly excludes MC-truth-only neutral hadron sub-species (neutron, K0L, Lambda) per arXiv:2510.24066
QG_EXP_PID_CLASSES = 5  # [photon, charged_hadron, neutral_hadron, electron, muon]


def map_pdgid_to_qg_exp(pdgid: np.ndarray) -> np.ndarray:
    """Map PDG IDs strictly to experimentally reconstructible `QG_exp` (5-class one-hot + charge).

    Global context (Review Pass 1 / Preregistration §2.2):
        Never leaks MC-truth neutral hadron sub-identities (K0L vs neutron) into `QG_exp`.
        Output shape: `(..., 6)` = `[is_photon, is_charged_hadron, is_neutral_hadron,
        is_electron, is_muon, charge]`.
    """
    pid = np.asarray(pdgid, dtype=np.int64)
    abs_pid = np.abs(pid)
    out = np.zeros((*pid.shape, 6), dtype=np.float32)

    is_photon = abs_pid == 22
    is_elec = abs_pid == 11
    is_muon = abs_pid == 13
    # Standard charged hadrons in EnergyFlow QG: pi+-(211), K+-(321), p/pbar(2212)
    is_ch_had = np.isin(abs_pid, (211, 321, 2212))
    # Standard neutral hadrons: K0L(130), n/nbar(2112), K0S(310), Lambda(3122)
    is_neu_had = (~is_photon) & (~is_elec) & (~is_muon) & (~is_ch_had) & (abs_pid > 0)

    out[..., 0] = is_photon.astype(np.float32)
    out[..., 1] = is_ch_had.astype(np.float32)
    out[..., 2] = is_neu_had.astype(np.float32)
    out[..., 3] = is_elec.astype(np.float32)
    out[..., 4] = is_muon.astype(np.float32)

    # Electric charge: leptons have opposite sign to PDG ID (+11 is e-, -11 is e+);
    # charged hadrons (+211 pi+, +321 K+, +2212 p) match PDG ID sign.
    charge = np.zeros(pid.shape, dtype=np.float32)
    charge[is_elec | is_muon] = -np.sign(pid[is_elec | is_muon]).astype(np.float32)
    charge[is_ch_had] = np.sign(pid[is_ch_had]).astype(np.float32)
    out[..., 5] = charge
    return out


def compute_jet_fingerprints(offsets: np.ndarray, p4_flat: np.ndarray, max_jets: int = 50_000) -> set[bytes]:
    """Compute exact SHA-256 fingerprints of quantized constituent 4-momenta to audit zero split overlap.

    Global context:
        Used in `tests/test_data_integrity.py` and data preparation logs to verify that `train`,
        `val`, and `test` splits share zero duplicate jets (zero data leakage).
    """
    n_jets = min(len(offsets) - 1, max_jets)
    fps: set[bytes] = set()
    for i in range(n_jets):
        s, e = int(offsets[i]), int(offsets[i + 1])
        # Round to 1e-4 GeV and sort lexicographically so fingerprints are permutation-invariant
        arr = np.round(p4_flat[s:e].astype(np.float64), 4)
        if len(arr) > 1:
            order = np.lexsort((arr[:, 3], arr[:, 2], arr[:, 1], arr[:, 0]))
            arr = arr[order]
        fps.add(hashlib.sha256(arr.tobytes()).digest()[:16])
    return fps


@dataclass
class JetSample:
    """Single jet container in canonical physical representation."""

    p4: np.ndarray  # (N_i, 4) float32 physical (E, px, py, pz) in GeV
    extra_scalars: np.ndarray | None  # (N_i, C_extra) float32 (e.g., QG_exp PID+charge or JetClass PID+d0/dz)
    label: int  # integer class index
    index: int  # canonical split index


class CSRJetDataset(Dataset):
    """RAM-resident or lazy HDF5-backed CSR jet dataset with optional negative-control corruptions.

    Global context:
        Automatically switches to lazy HDF5 slicing (`lazy=True`) for >2M-jet splits (such as
        JetClass-10M train and 20M test) to stay well within 32 GB host RAM (Review Pass 2 C7),
        while keeping Top (1.2M, ~0.95 GB) and QG_exp (1.6M, ~1.2 GB) resident in RAM for fast
        random access. Exposes `shuffle_labels` (`T1-C1a`) and `shuffle_features` (`T1-C1b`).
    """

    def __init__(
        self,
        offsets: np.ndarray,
        p4_flat: np.ndarray | None,
        labels: np.ndarray,
        extra_flat: np.ndarray | None = None,
        max_constituents: int = 128,
        shuffle_labels: bool = False,
        shuffle_features: bool = False,
        control_seed: int = 1337,
        h5_path: Path | None = None,
        has_extra: bool = False,
        extra_dim: int = 0,
    ) -> None:
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.p4_flat = None if p4_flat is None else np.asarray(p4_flat, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64).copy()
        self.extra_flat = None if extra_flat is None else np.asarray(extra_flat, dtype=np.float32)
        self.max_constituents = max_constituents
        self.n_jets = len(self.labels)
        self._h5_path = h5_path
        self._h5_file: h5py.File | None = None
        self._has_extra = has_extra or (self.extra_flat is not None)
        self._extra_dim = int(self.extra_flat.shape[-1]) if self.extra_flat is not None else int(extra_dim)

        if len(self.offsets) != self.n_jets + 1:
            raise ValueError(f"offsets length {len(self.offsets)} != n_jets + 1 ({self.n_jets + 1})")

        rng = np.random.default_rng(control_seed)
        if shuffle_labels:
            # T1-C1a: randomly permute labels across jets; expected test AUC = 0.500
            rng.shuffle(self.labels)

        self.feature_perm: np.ndarray | None = None
        if shuffle_features:
            # T1-C1b: pair jet i's label with a random other jet's constituents; expected AUC = 0.500
            self.feature_perm = rng.permutation(self.n_jets)

    def _ensure_h5(self) -> h5py.File:
        if self._h5_file is None:
            if self._h5_path is None:
                raise RuntimeError("Lazy CSRJetDataset missing h5_path")
            self._h5_file = h5py.File(self._h5_path, "r")
        return self._h5_file

    @classmethod
    def from_csr_h5(
        cls,
        path: str | Path,
        max_jets: int | None = None,
        max_constituents: int = 128,
        shuffle_labels: bool = False,
        shuffle_features: bool = False,
        control_seed: int = 1337,
        lazy: bool | None = None,
    ) -> CSRJetDataset:
        """Load a canonical `.csr.h5` file (eager in RAM <= 2M jets; lazy HDF5 > 2M jets)."""
        h5_path = Path(path)
        if not h5_path.exists():
            raise FileNotFoundError(f"CSR dataset file not found: {h5_path}")
        with h5py.File(h5_path, "r") as f:
            n_total = len(f["labels"])
            n_use = n_total if max_jets is None else min(n_total, max_jets)
            use_lazy = (n_use > 2_000_000) if lazy is None else bool(lazy)
            offsets = f["offsets"][: n_use + 1].astype(np.int64)
            labels = f["labels"][:n_use].astype(np.int64)
            has_ex = "extra_scalars" in f
            ex_dim = int(f["extra_scalars"].shape[-1]) if has_ex else 0
            if use_lazy:
                p4_flat = None
                extra_flat = None
            else:
                end_ptr = int(offsets[-1])
                p4_flat = f["p4"][:end_ptr].astype(np.float32)
                extra_flat = f["extra_scalars"][:end_ptr].astype(np.float32) if has_ex else None
        return cls(
            offsets=offsets,
            p4_flat=p4_flat,
            labels=labels,
            extra_flat=extra_flat,
            max_constituents=max_constituents,
            shuffle_labels=shuffle_labels,
            shuffle_features=shuffle_features,
            control_seed=control_seed,
            h5_path=h5_path if use_lazy else None,
            has_extra=has_ex,
            extra_dim=ex_dim,
        )

    @property
    def extra_scalar_dim(self) -> int:
        """Number of dataset-specific particle scalar features (0 for Top, 6 for QG_exp, 10 for JetClass)."""
        return self._extra_dim

    def get_p4_slice(self, idx: int) -> np.ndarray:
        """Read constituent 4-momenta for jet `idx` from RAM or lazy HDF5 cleanly."""
        s = int(self.offsets[idx])
        e = min(int(self.offsets[idx + 1]), s + self.max_constituents)
        if self.p4_flat is not None:
            return self.p4_flat[s:e]
        return np.asarray(self._ensure_h5()["p4"][s:e], dtype=np.float32)

    def __len__(self) -> int:
        return self.n_jets

    def __getitem__(self, idx: int) -> JetSample:
        feat_idx = int(self.feature_perm[idx]) if self.feature_perm is not None else idx
        s = int(self.offsets[feat_idx])
        e = min(int(self.offsets[feat_idx + 1]), s + self.max_constituents)
        if self.p4_flat is not None:
            p4 = self.p4_flat[s:e]
            extra = None if self.extra_flat is None else self.extra_flat[s:e]
        else:
            hf = self._ensure_h5()
            p4 = np.asarray(hf["p4"][s:e], dtype=np.float32)
            extra = np.asarray(hf["extra_scalars"][s:e], dtype=np.float32) if self._has_extra else None
        return JetSample(p4=p4, extra_scalars=extra, label=int(self.labels[idx]), index=idx)


def build_synthetic_top_dataset(
    n_jets: int = 512,
    seed: int = 42,
    max_constituents: int = 48,
    min_constituents: int = 16,
    massive_constituents: bool = False,
) -> CSRJetDataset:
    """Generate a physically realistic synthetic 3-prong Top vs. 1-prong QCD CSR dataset.

    Global context:
        Used for fast TDD (`tests/`), equivariance checks, and smoke pipeline runs before
        downloading multi-gigabyte real datasets. Signal jets have 3 hard subjets summing to
        ~173 GeV mass at pT ~ 600 GeV; background jets have 1 hard prong + soft radiation.
    """
    rng = np.random.default_rng(seed)
    labels = np.zeros(n_jets, dtype=np.int64)
    labels[n_jets // 2 :] = 1
    rng.shuffle(labels)

    p4_list: list[np.ndarray] = []
    offsets = np.zeros(n_jets + 1, dtype=np.int64)
    cursor = 0

    for i in range(n_jets):
        is_top = labels[i] == 1
        n_part = int(rng.integers(min_constituents, max_constituents + 1))
        jet_pt = float(rng.uniform(550.0, 650.0))
        jet_eta = float(rng.uniform(-1.5, 1.5))
        jet_phi = float(rng.uniform(-np.pi, np.pi))

        if is_top:
            # 3 separated subjets around the jet axis producing a ~173 GeV invariant mass peak
            sub_deta = rng.uniform(-0.35, 0.35, size=3)
            sub_dphi = rng.uniform(-0.35, 0.35, size=3)
            sub_deta -= sub_deta.mean()
            sub_dphi -= sub_dphi.mean()
            assign = rng.integers(0, 3, size=n_part)
            deta = sub_deta[assign] + rng.normal(0.0, 0.08, size=n_part)
            dphi = sub_dphi[assign] + rng.normal(0.0, 0.08, size=n_part)
        else:
            # 1 core prong + wider soft QCD shower
            deta = rng.normal(0.0, 0.16, size=n_part)
            dphi = rng.normal(0.0, 0.16, size=n_part)

        # Exponentially falling constituent energy fractions sorted descending by pT
        raw_w = rng.gamma(shape=1.4 if is_top else 0.9, scale=1.0, size=n_part)
        pts = jet_pt * (raw_w / raw_w.sum())
        order = np.argsort(-pts)
        pts = pts[order]
        etas = jet_eta + deta[order]
        phis = jet_phi + dphi[order]

        px = pts * np.cos(phis)
        py = pts * np.sin(phis)
        pz = pts * np.sinh(etas)
        masses = rng.uniform(0.14, 0.94, size=n_part) if massive_constituents else np.zeros(n_part)
        energy = np.sqrt(px * px + py * py + pz * pz + masses * masses)
        p4 = np.stack([energy, px, py, pz], axis=-1).astype(np.float32)

        p4_list.append(p4)
        cursor += n_part
        offsets[i + 1] = cursor

    return CSRJetDataset(
        offsets=offsets,
        p4_flat=np.concatenate(p4_list, axis=0),
        labels=labels,
        extra_flat=None,
        max_constituents=max_constituents,
    )


def compute_detector_frame_features(
    p4: torch.Tensor,
    valid_mask: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive exact detector-frame `(deta, dphi, log_pt, log_E, log_pt_rel, log_E_rel, dR)` & jet kinematics.

    Global context:
        Matches `ParT` (`arXiv:2202.03772`), `OmniLearned` (`arXiv:2510.24066`), and `tagging-guide`
        auxiliary scalars directly from physical 4-momenta `(E, px, py, pz)` so both tracks see
        100% consistent kinematics from the same jets.
    """
    p64 = p4.to(torch.float64)
    m = valid_mask.to(torch.bool)
    p_masked = p64 * m.unsqueeze(-1).to(torch.float64)

    # Jet 4-momentum & detector coordinates
    jet_p4 = p_masked.sum(dim=1)  # (B, 4)
    jet_e = jet_p4[:, 0].clamp(min=eps)
    jet_px, jet_py, jet_pz = jet_p4[:, 1], jet_p4[:, 2], jet_p4[:, 3]
    jet_pt = torch.sqrt((jet_px * jet_px + jet_py * jet_py).clamp(min=eps * eps))
    jet_p = torch.sqrt((jet_px * jet_px + jet_py * jet_py + jet_pz * jet_pz).clamp(min=eps * eps))
    jet_eta = 0.5 * torch.log((jet_p + jet_pz).clamp(min=eps) / (jet_p - jet_pz).clamp(min=eps))
    jet_phi = torch.atan2(jet_py, jet_px)
    jet_m = torch.sqrt((jet_e * jet_e - jet_p * jet_p).clamp(min=0.0))
    jet_n = m.sum(dim=1).to(torch.float64)

    # Constituent coordinates
    e = p_masked[..., 0].clamp(min=eps)
    px, py, pz = p_masked[..., 1], p_masked[..., 2], p_masked[..., 3]
    pt = torch.sqrt((px * px + py * py).clamp(min=eps * eps))
    p_abs = torch.sqrt((px * px + py * py + pz * pz).clamp(min=eps * eps))
    eta = 0.5 * torch.log((p_abs + pz).clamp(min=eps) / (p_abs - pz).clamp(min=eps))
    phi = torch.atan2(py, px)

    deta = eta - jet_eta.unsqueeze(1)
    dphi = torch.remainder(phi - jet_phi.unsqueeze(1) + torch.pi, 2.0 * torch.pi) - torch.pi
    dr = torch.sqrt((deta * deta + dphi * dphi).clamp(min=eps * eps))
    log_pt = torch.log(pt)
    log_e = torch.log(e)
    log_pt_rel = torch.log((pt / jet_pt.unsqueeze(1)).clamp(min=eps))
    log_e_rel = torch.log((e / jet_e.unsqueeze(1)).clamp(min=eps))

    part_feats = torch.stack([deta, dphi, log_pt, log_e, log_pt_rel, log_e_rel, dr], dim=-1)
    part_feats = torch.where(m.unsqueeze(-1), part_feats, torch.zeros_like(part_feats))
    jet_feats = torch.stack([jet_pt, jet_eta, jet_m, jet_n], dim=-1)
    return part_feats.to(torch.float32), jet_feats.to(torch.float32)


class JetCollator:
    """Dynamic batch-local collator producing unified tensors for Track 1 and Track 2 models.

    Global context:
        Pads every batch only to `N_max = max_b len(jet_b)` (plus 3 spurions if enabled) instead
        of static `200`, cutting attention FLOPs and VRAM by ~4-7x while keeping zero padding leakage.
        Supports:
          - `auxiliary_scalars="none"` (default Track 1, exact raw-input O(1,3), Review Pass 1 C6)
          - `auxiliary_scalars="all"` (Tier-2 ablation `T1-A6` only)
          - `include_detector_features=True` (for ParT `T1-B4`, PFN `T1-C2`, and Track 2 `OmniLearned`)
    """

    def __init__(
        self,
        include_spurions: bool = True,
        auxiliary_scalars: str = "none",
        include_detector_features: bool = False,
    ) -> None:
        if auxiliary_scalars not in ("none", "all"):
            raise ValueError(f"auxiliary_scalars must be 'none' or 'all', got '{auxiliary_scalars}'")
        self.include_spurions = include_spurions
        self.auxiliary_scalars = auxiliary_scalars
        self.include_detector_features = include_detector_features

    def __call__(self, batch: list[JetSample]) -> dict[str, torch.Tensor]:
        b = len(batch)
        max_part = max(max(len(s.p4) for s in batch), 1)
        n_spur = 3 if self.include_spurions else 0
        total_len = max_part + n_spur

        extra_dim = 0 if batch[0].extra_scalars is None else int(batch[0].extra_scalars.shape[-1])
        # Real particle 4-momenta & validity mask
        p4_part = torch.zeros(b, max_part, 4, dtype=torch.float32)
        part_mask = torch.zeros(b, max_part, dtype=torch.bool)
        extra_part = torch.zeros(b, max_part, extra_dim, dtype=torch.float32) if extra_dim > 0 else None
        labels = torch.empty(b, dtype=torch.long)
        indices = torch.empty(b, dtype=torch.long)

        for i, sample in enumerate(batch):
            n_i = len(sample.p4)
            if n_i > 0:
                p4_part[i, :n_i] = torch.from_numpy(sample.p4)
                part_mask[i, :n_i] = True
                if extra_part is not None and sample.extra_scalars is not None:
                    extra_part[i, :n_i] = torch.from_numpy(sample.extra_scalars)
            labels[i] = sample.label
            indices[i] = sample.index

        # Token-type one-hot scalars: [is_particle, is_beam_pos, is_beam_neg, is_time] (or [is_particle])
        type_dim = 4 if self.include_spurions else 1
        aux_dim = 7 if self.auxiliary_scalars == "all" else 0
        s_dim = type_dim + extra_dim + aux_dim

        fourmomenta = torch.zeros(b, total_len, 4, dtype=torch.float32)
        scalars = torch.zeros(b, total_len, s_dim, dtype=torch.float32)
        mask = torch.zeros(b, total_len, dtype=torch.bool)
        is_spurion = torch.zeros(b, total_len, dtype=torch.bool)

        fourmomenta[:, :max_part] = p4_part
        mask[:, :max_part] = part_mask
        scalars[:, :max_part, 0] = part_mask.to(torch.float32)

        col = type_dim
        if extra_part is not None:
            scalars[:, :max_part, col : col + extra_dim] = extra_part
            col += extra_dim

        det_part: torch.Tensor | None = None
        det_jet: torch.Tensor | None = None
        if self.auxiliary_scalars == "all" or self.include_detector_features:
            det_part, det_jet = compute_detector_frame_features(p4_part, part_mask)
            if self.auxiliary_scalars == "all":
                scalars[:, :max_part, col : col + 7] = det_part

        if self.include_spurions:
            spur = build_beam_time_spurions(b, device="cpu", dtype=torch.float32)
            fourmomenta[:, max_part:] = spur
            mask[:, max_part:] = True
            is_spurion[:, max_part:] = True
            # Distinct one-hot channels for n_+, n_-, and t
            scalars[:, max_part + 0, 1] = 1.0
            scalars[:, max_part + 1, 2] = 1.0
            scalars[:, max_part + 2, 3] = 1.0

        out: dict[str, torch.Tensor] = {
            "fourmomenta": fourmomenta,
            "scalars": scalars,
            "mask": mask,
            "is_spurion": is_spurion,
            "part_p4": p4_part,
            "part_mask": part_mask,
            "labels": labels,
            "indices": indices,
        }
        if extra_part is not None:
            out["part_extra"] = extra_part
        if det_part is not None and det_jet is not None:
            out["det_part"] = det_part
            out["det_jet"] = det_jet
        return out
