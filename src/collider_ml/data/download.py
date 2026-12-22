"""Idempotent dataset and pretrained checkpoint downloaders with MD5 verification and CSR conversion.

Global context:
    Downloads official benchmark archives directly into `D:\\AI\\shared\\...` (configured via
    `.env`, outside Git), verifies checksums via Zenodo's official REST API, and converts
    Top Tagging, QG_exp, and JetClass into our canonical `.csr.h5` format.
    Existing caches bypass download verification. Use scripts/audit_splits.py on Top and QG.

References:
    - Top Tagging: https://zenodo.org/records/2603256 (arXiv:1902.09914)
    - Quark-Gluon: https://zenodo.org/records/3164691 (arXiv:1810.05165)
    - JetClass: https://zenodo.org/records/6619768 (arXiv:2202.03772)
    - OmniLearned Checkpoints: https://portal.nersc.gov/cfs/m4567/checkpoints/ (arXiv:2510.24066)
"""

from __future__ import annotations

import hashlib
import tarfile
from pathlib import Path
from typing import Any

import awkward as ak
import h5py
import hdf5plugin  # noqa: F401  # Registers Blosc/LZ4 HDF5 filters for Zenodo PyTables files
import numpy as np
import requests
import uproot
from tqdm import tqdm

from collider_ml.data.datasets import map_pdgid_to_qg_exp
from collider_ml.evaluation.metrics import JETCLASS_CLASSES

ZENODO_RECORDS = {
    "top": 2603256,
    "qg": 3164691,
    "jetclass": 6619768,
}

OMNILEARNED_BASE_URL = "https://portal.nersc.gov/cfs/m4567/checkpoints"
OMNILEARNED_FILES = {
    "s": "best_model_pretrain_s.pt",
    "m": "best_model_pretrain_m.pt",
    "l": "best_model_pretrain_l.pt",
}


def md5_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute hex MD5 checksum of a local file in streaming chunks."""
    h = hashlib.md5()
    with path.open("rb") as f:
        while block := f.read(chunk_size):
            h.update(block)
    return h.hexdigest()


def download_stream(url: str, dest: Path, expected_md5: str | None = None, desc: str | None = None) -> Path:
    """Download `url` to `dest` with resume support, atomic rename, and optional MD5 verification."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if expected_md5 is None or md5_file(dest) == expected_md5:
            return dest
        # Corrupted existing file: remove and re-download
        dest.unlink()

    part = dest.with_suffix(dest.suffix + ".part")
    resume_pos = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={resume_pos}-"} if resume_pos > 0 else {}

    with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
        if resp.status_code == 416:
            # Partial file already complete
            pass
        else:
            resp.raise_for_status()
            if resp.status_code == 200:
                resume_pos = 0
                mode = "wb"
            else:
                mode = "ab"
            total = int(resp.headers.get("content-length", 0)) + resume_pos
            with (
                part.open(mode) as f,
                tqdm(
                    total=total if total > 0 else None,
                    initial=resume_pos,
                    unit="B",
                    unit_scale=True,
                    desc=desc or dest.name,
                ) as pbar,
            ):
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))

    if expected_md5 is not None:
        got = md5_file(part)
        if got != expected_md5:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"MD5 mismatch for {dest.name}: expected {expected_md5}, got {got}")

    part.replace(dest)
    return dest


def fetch_zenodo_files(record_id: int) -> dict[str, dict[str, Any]]:
    """Query Zenodo REST API for exact file download URLs, sizes, and MD5 checksums."""
    resp = requests.get(f"https://zenodo.org/api/records/{record_id}", timeout=30)
    resp.raise_for_status()
    data = resp.json()
    out: dict[str, dict[str, Any]] = {}
    for item in data.get("files", []):
        key = item["key"]
        checksum = item.get("checksum", "")
        md5_val = checksum.split(":", 1)[1] if checksum.startswith("md5:") else None
        out[key] = {
            "url": item["links"]["self"],
            "size": int(item.get("size", 0)),
            "md5": md5_val,
        }
    return out


def convert_top_h5_to_csr(raw_h5: Path, out_csr_h5: Path, chunk_size: int = 50_000) -> Path:
    """Convert official Zenodo 2603256 PyTables `*.h5` into fast pure-h5py `.csr.h5` format.

    Local explanation:
        Reads the PyTables structured array `table/table` directly via `h5py` (no PyTables
        dependency required), strips zero-padded constituents (`E <= 0`), and writes compact
        CSR arrays (`offsets`, `p4`, `labels`).
    """
    if out_csr_h5.exists():
        return out_csr_h5
    out_csr_h5.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csr_h5.with_suffix(".csr.h5.tmp")

    with h5py.File(raw_h5, "r") as src:
        # Handle official Zenodo PyTables layout: `table/table` compound dataset
        if "table" in src and isinstance(src["table"], h5py.Group) and "table" in src["table"]:
            ds = src["table"]["table"]
            n_jets = ds.shape[0]
            # Locate float block containing 200*4 4-momenta (and optionally truth columns) + int label block
            names = ds.dtype.names or ()
            float_field = next(n for n in names if n.startswith("values_block") and ds.dtype[n].base.kind == "f")
            int_field = next(n for n in names if n.startswith("values_block") and ds.dtype[n].base.kind in ("i", "u"))

            # Verify exact column order from PyTables `values_block_*_kind` / `non_index_axes` metadata (Review Pass 2 C8)
            label_col = -1
            kind_key = f"{int_field}_kind"
            if kind_key in ds.attrs:
                raw_kind = str(ds.attrs[kind_key])
                if "is_signal_new" in raw_kind and "ttv" in raw_kind:
                    label_col = 1 if raw_kind.index("ttv") < raw_kind.index("is_signal_new") else 0
            elif "non_index_axes" in src["table"].attrs:
                raw_axes = str(src["table"].attrs["non_index_axes"])
                if "ttv" in raw_axes and "is_signal_new" in raw_axes:
                    label_col = 1 if raw_axes.index("ttv") < raw_axes.index("is_signal_new") else 0

            # Stream chunks to build CSR arrays cleanly without exceeding 2 GB RAM
            p4_chunks: list[np.ndarray] = []
            labels_list: list[np.ndarray] = []
            offsets = np.zeros(n_jets + 1, dtype=np.int64)
            cursor = 0

            for start in tqdm(range(0, n_jets, chunk_size), desc=f"Converting {raw_h5.name}"):
                end = min(start + chunk_size, n_jets)
                sl = ds[start:end]
                fblock = np.asarray(sl[float_field], dtype=np.float32)
                iblock = np.asarray(sl[int_field])
                # First 800 floats are E_0, PX_0, PY_0, PZ_0, ..., E_199, PX_199, PY_199, PZ_199
                p4 = fblock[:, :800].reshape(-1, 200, 4)
                lbl = iblock[:, label_col] if iblock.ndim == 2 else iblock
                labels_list.append(lbl.astype(np.int64))

                valid = p4[:, :, 0] > 0.0
                counts = valid.sum(axis=1)
                offsets[start + 1 : end + 1] = cursor + np.cumsum(counts)
                cursor = int(offsets[end])
                p4_chunks.append(p4[valid])

            p4_flat = np.concatenate(p4_chunks, axis=0)
            labels_all = np.concatenate(labels_list, axis=0)
            # Strictly guard against accidentally reading `ttv` split column instead of binary `is_signal_new`
            uniq = set(np.unique(labels_all).tolist())
            if uniq != {0, 1} or not (0.45 < float(labels_all.mean()) < 0.55):
                raise RuntimeError(
                    f"Top Tagging label validation failed in {raw_h5.name}: unique={uniq}, mean={labels_all.mean():.4f}"
                )
        else:
            raise RuntimeError(f"Unrecognized HDF5 schema in {raw_h5}: keys={list(src.keys())}")

    with h5py.File(tmp, "w") as dst:
        dst.create_dataset("offsets", data=offsets, dtype="int64")
        dst.create_dataset("p4", data=p4_flat, dtype="float32")
        dst.create_dataset("labels", data=labels_all, dtype="int64")
        dst.attrs["source_file"] = raw_h5.name
        dst.attrs["dataset"] = "top_tagging_zenodo_2603256"

    tmp.replace(out_csr_h5)
    return out_csr_h5


def prepare_top_dataset(data_dir: str | Path) -> dict[str, Path]:
    """Download official Zenodo 2603256 Top Tagging HDF5s and convert to `.csr.h5`."""
    root = Path(data_dir) / "top"
    raw_dir = root / "raw"
    csr_dir = root / "csr"
    raw_dir.mkdir(parents=True, exist_ok=True)
    csr_dir.mkdir(parents=True, exist_ok=True)

    paths = {s: csr_dir / f"{s}.csr.h5" for s in ("train", "val", "test")}
    if all(p.exists() for p in paths.values()):
        return paths

    meta = fetch_zenodo_files(ZENODO_RECORDS["top"])
    for split in ("train", "val", "test"):
        fname = f"{split}.h5"
        if fname not in meta:
            raise RuntimeError(f"{fname} not found in Zenodo record {ZENODO_RECORDS['top']}")
        raw_path = download_stream(meta[fname]["url"], raw_dir / fname, expected_md5=meta[fname]["md5"], desc=f"Top {fname}")
        convert_top_h5_to_csr(raw_path, paths[split])
    return paths


def prepare_qg_exp_dataset(data_dir: str | Path) -> dict[str, Path]:
    """Download Zenodo 3164691 QG files (20 x 100k = 2M jets) and convert to `QG_exp` `.csr.h5`.

    Project split by file index. Zenodo specifies the data, not this partition:
      - train: first 16 files (1,600,000 jets)
      - val: files 16..17 (200,000 jets)
      - test: files 18..19 (200,000 jets)
    """
    root = Path(data_dir) / "qg_exp"
    raw_dir = root / "raw"
    csr_dir = root / "csr"
    raw_dir.mkdir(parents=True, exist_ok=True)
    csr_dir.mkdir(parents=True, exist_ok=True)

    paths = {s: csr_dir / f"{s}.csr.h5" for s in ("train", "val", "test")}
    if all(p.exists() for p in paths.values()):
        return paths

    meta = fetch_zenodo_files(ZENODO_RECORDS["qg"])
    file_names = ["QG_jets.npz"] + [f"QG_jets_{i}.npz" for i in range(1, 20)]
    split_ranges = {"train": file_names[:16], "val": file_names[16:18], "test": file_names[18:20]}

    for split, fnames in split_ranges.items():
        if paths[split].exists():
            continue
        p4_chunks: list[np.ndarray] = []
        extra_chunks: list[np.ndarray] = []
        label_chunks: list[np.ndarray] = []
        counts_chunks: list[np.ndarray] = []

        for fname in fnames:
            info = meta[fname]
            npz_path = download_stream(info["url"], raw_dir / fname, expected_md5=info["md5"], desc=f"QG {fname}")
            arr = np.load(npz_path)
            x = arr["X"].astype(np.float64)  # (100000, M, 4): (pt, y, phi, pdgid)
            y = arr["y"].astype(np.int64)
            valid = x[:, :, 0] > 0.0
            counts_chunks.append(valid.sum(axis=1))
            label_chunks.append(y)

            xv = x[valid]
            pt, rap, phi, pdgid = xv[:, 0], xv[:, 1], xv[:, 2], xv[:, 3]
            px = pt * np.cos(phi)
            py = pt * np.sin(phi)
            # Massless approximation using the provided rapidity. Do not recover
            # species masses from the generator-only identities (Zenodo 3164691).
            pz = pt * np.sinh(rap)
            en = pt * np.cosh(rap)
            p4_chunks.append(np.stack([en, px, py, pz], axis=-1).astype(np.float32))
            extra_chunks.append(map_pdgid_to_qg_exp(pdgid))

        counts = np.concatenate(counts_chunks, axis=0)
        offsets = np.zeros(len(counts) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(counts)
        tmp = paths[split].with_suffix(".csr.h5.tmp")
        with h5py.File(tmp, "w") as dst:
            dst.create_dataset("offsets", data=offsets, dtype="int64")
            dst.create_dataset("p4", data=np.concatenate(p4_chunks, axis=0), dtype="float32")
            dst.create_dataset("extra_scalars", data=np.concatenate(extra_chunks, axis=0), dtype="float32")
            dst.create_dataset("labels", data=np.concatenate(label_chunks, axis=0), dtype="int64")
            dst.attrs["dataset"] = "qg_exp_zenodo_3164691"
        tmp.replace(paths[split])
    return paths


def _jetclass_root_to_csr(root_files: list[Path], out_csr_h5: Path, max_per_file: int | None = None) -> Path:
    """Convert extracted JetClass `.root` files into `.csr.h5` with exact 10-class labels & PIDs."""
    if out_csr_h5.exists():
        return out_csr_h5
    out_csr_h5.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csr_h5.with_suffix(".csr.h5.tmp")

    # Map JetClass file prefix to canonical class index 0..9 matching JETCLASS_CLASSES
    prefix_map = {
        "ZJetsToNuNu": 0,
        "HToBB": 1,
        "HToCC": 2,
        "HToGG": 3,
        "HToWW4Q": 4,
        "HToWW2Q1L": 5,
        "ZToQQ": 6,
        "WToQQ": 7,
        "TTBar_": 8,
        "TTBarLep": 9,
    }
    branches = [
        "part_px",
        "part_py",
        "part_pz",
        "part_energy",
        "part_charge",
        "part_isChargedHadron",
        "part_isNeutralHadron",
        "part_isPhoton",
        "part_isElectron",
        "part_isMuon",
        "part_d0val",
        "part_d0err",
        "part_dzval",
        "part_dzerr",
    ]

    # Interleave whole files. Short row prefixes can still be single class.
    by_class: dict[int, list[Path]] = {c: [] for c in range(10)}
    for rf in sorted(root_files):
        cls_idx = next((idx for pref, idx in prefix_map.items() if rf.name.startswith(pref)), None)
        if cls_idx is not None:
            by_class[cls_idx].append(rf)
    interleaved: list[tuple[int, Path]] = []
    max_rounds = max((len(v) for v in by_class.values()), default=0)
    for r_idx in range(max_rounds):
        for c_idx in range(10):
            if r_idx < len(by_class[c_idx]):
                interleaved.append((c_idx, by_class[c_idx][r_idx]))

    # Stream directly into resizable HDF5 datasets to stay well within 32 GB RAM for 20M test jets
    with h5py.File(tmp, "w") as dst:
        d_off = dst.create_dataset("offsets", shape=(1,), maxshape=(None,), dtype="int64", chunks=(100_000,))
        d_off[0] = 0
        d_p4 = dst.create_dataset("p4", shape=(0, 4), maxshape=(None, 4), dtype="float32", chunks=(500_000, 4))
        d_ex = dst.create_dataset("extra_scalars", shape=(0, 10), maxshape=(None, 10), dtype="float32", chunks=(500_000, 10))
        d_y = dst.create_dataset("labels", shape=(0,), maxshape=(None,), dtype="int64", chunks=(100_000,))

        total_jets = 0
        total_parts = 0

        for cls_idx, rf in tqdm(interleaved, desc=f"JetClass -> {out_csr_h5.name}"):
            with uproot.open(rf) as uf:
                tree = uf["tree"]
                arr = tree.arrays(branches, entry_stop=max_per_file, library="ak")
                # Safe vectorized awkward counts & flattening respecting `entry_stop` slices (Review Pass 2 C6)
                counts = ak.to_numpy(ak.num(arr["part_energy"], axis=1)).astype(np.int64)
                n_j = len(counts)
                e_f = ak.to_numpy(ak.flatten(arr["part_energy"], axis=1)).astype(np.float32)
                px_f = ak.to_numpy(ak.flatten(arr["part_px"], axis=1)).astype(np.float32)
                py_f = ak.to_numpy(ak.flatten(arr["part_py"], axis=1)).astype(np.float32)
                pz_f = ak.to_numpy(ak.flatten(arr["part_pz"], axis=1)).astype(np.float32)

                p4_block = np.stack([e_f, px_f, py_f, pz_f], axis=-1)
                if len(p4_block) != int(counts.sum()):
                    raise RuntimeError(f"Awkward flatten length mismatch in {rf.name}: {len(p4_block)} != {int(counts.sum())}")
                ex_cols = []
                for bname in branches[4:]:
                    flat = ak.to_numpy(ak.flatten(arr[bname], axis=1)).astype(np.float32)
                    # Apply ParT tanh compression to impact parameters d0/dz
                    if bname in ("part_d0val", "part_dzval"):
                        flat = np.tanh(flat)
                    elif bname in ("part_d0err", "part_dzerr"):
                        flat = np.clip(flat, 0.0, 1.0)
                    ex_cols.append(flat)
                ex_block = np.stack(ex_cols, axis=-1)

                n_p = len(p4_block)
                new_off = total_parts + np.cumsum(counts)

                d_off.resize((total_jets + n_j + 1,))
                d_off[total_jets + 1 :] = new_off
                d_p4.resize((total_parts + n_p, 4))
                d_p4[total_parts:] = p4_block
                d_ex.resize((total_parts + n_p, 10))
                d_ex[total_parts:] = ex_block
                d_y.resize((total_jets + n_j,))
                d_y[total_jets:] = cls_idx

                total_jets += n_j
                total_parts += n_p

        dst.attrs["classes"] = list(JETCLASS_CLASSES)
        dst.attrs["dataset"] = "jetclass_zenodo_6619768"

    tmp.replace(out_csr_h5)
    return out_csr_h5


def prepare_jetclass_10m_dataset(data_dir: str | Path) -> dict[str, Path]:
    """Download JetClass-10M (`part0` 10M train, 500k stratified val, FULL 20M test)."""
    root = Path(data_dir) / "jetclass_10m"
    raw_dir = root / "raw"
    csr_dir = root / "csr"
    raw_dir.mkdir(parents=True, exist_ok=True)
    csr_dir.mkdir(parents=True, exist_ok=True)

    paths = {s: csr_dir / f"{s}.csr.h5" for s in ("train", "val", "test")}
    if all(p.exists() for p in paths.values()):
        return paths

    meta = fetch_zenodo_files(ZENODO_RECORDS["jetclass"])
    specs = [
        ("train", "JetClass_Pythia_train_100M_part0.tar", None),
        # Stratified 500k val = 5 files/class * 10k jets/file = 50k/class * 10 classes = 500k total
        ("val", "JetClass_Pythia_val_5M.tar", 10_000),
        ("test", "JetClass_Pythia_test_20M.tar", None),
    ]
    for split, tar_name, max_per_file in specs:
        if paths[split].exists():
            continue
        info = meta[tar_name]
        tar_path = download_stream(info["url"], raw_dir / tar_name, expected_md5=info["md5"], desc=f"JetClass {split}")
        ext_dir = raw_dir / split
        if not ext_dir.exists() or not list(ext_dir.rglob("*.root")):
            ext_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar_path, "r") as tf:
                tf.extractall(ext_dir, filter="data")
        root_files = list(ext_dir.rglob("*.root"))
        _jetclass_root_to_csr(root_files, paths[split], max_per_file=max_per_file)
    return paths


def download_omnilearned_checkpoint(pretrained_dir: str | Path, size: str = "s") -> Path:
    """Download official NERSC `OmniLearned` pretrained checkpoint (`s`, `m`, or `l`)."""
    if size not in OMNILEARNED_FILES:
        raise ValueError(f"Unknown OmniLearned size '{size}'. Choose from 's', 'm', 'l'.")
    fname = OMNILEARNED_FILES[size]
    dest = Path(pretrained_dir) / fname
    url = f"{OMNILEARNED_BASE_URL}/{fname}"
    return download_stream(url, dest, desc=f"OmniLearned-{size}")
