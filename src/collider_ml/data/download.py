"""Download datasets and pretrained checkpoints. Verify Zenodo archives before conversion.

Global context:
    Downloads official benchmark archives directly into `D:\\AI\\shared\\...` (configured via
    `.env`, outside Git), verifies checksums via Zenodo's official REST API, and converts
    Top Tagging, QG_exp, and JetClass into our canonical `.csr.h5` format.
    Existing caches bypass download verification. Use scripts/audit_splits.py on Top and QG.
    The separate NERSC checkpoint download supplies no expected digest.

References:
    - Top Tagging: https://zenodo.org/records/2603256 (arXiv:1902.09914)
    - Quark-Gluon: https://zenodo.org/records/3164691 (arXiv:1810.05165)
    - JetClass: https://zenodo.org/records/6619768 (arXiv:2202.03772)
    - OmniLearned Checkpoints: https://portal.nersc.gov/cfs/m4567/checkpoints/ (arXiv:2510.24066)
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin  # noqa: F401  # Registers Blosc/LZ4 HDF5 filters for Zenodo PyTables files
import numpy as np
import requests
from tqdm import tqdm

from collider_ml.data.datasets import map_pdgid_to_qg_exp
from collider_ml.data.jetclass import PANELS, convert_archive, validate_cache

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
            # An unsatisfied range can occur at EOF. Only a supplied checksum
            # verifies the partial file below. https://www.rfc-editor.org/rfc/rfc9110#section-15.5.17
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

            # Infer the label position when metadata permits. The fallback selects the
            # final integer column. scripts/audit_splits.py checks the full expected schema separately.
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

            # Chunk the source read. Retained constituents stay in memory until concatenation.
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
        files = [
            download_stream(meta[name]["url"], raw_dir/name, expected_md5=meta[name]["md5"], desc=f"QG {name}")
            for name in fnames
        ]
        convert_qg_files(files, paths[split], "qg_exp_zenodo_3164691")
    return paths


def convert_qg_files(files: list[Path], target: Path, source: str) -> None:
    """Preserve file and jet order for both EnergyFlow generators.

    https://energyflow.network/docs/datasets/ describes the padded (pt, rapidity,
    azimuth, PDG ID) rows. Validate labels before any cast to integer.
    """
    if not files:
        raise ValueError("No QG source files")
    if target.exists():
        raise FileExistsError("Use a new destination")
    p4, extra, labels, counts = [], [], [], []
    for path in files:
        with np.load(path, allow_pickle=False) as raw:
            x, y = raw["X"], raw["y"]
        if (
            x.ndim != 3 or x.shape[2] != 4 or y.shape != (len(x),) or not len(x)
            or not np.isin(y, [0, 1]).all() or not np.isfinite(x).all()
        ):
            raise ValueError(f"Unexpected QG rows in {path.name}")
        labels.append(y.astype(np.int64))
        # Chunk intermediate calculations. Extracted inputs and retained output arrays still use RAM.
        for start in range(0, len(x), 10_000):
            block = x[start:start+10_000].astype(np.float64, copy=False)
            keep = block[..., 0] > 0
            n = keep.sum(axis=1)
            pt, rap, phi, pid = block[keep].T
            if (n == 0).any() or np.any(block[~keep] != 0) or (pid == 0).any():
                raise ValueError("Invalid padding, empty jet or missing PDG identifier")
            counts.append(n)
            # Same massless approximation as the original fit on Zenodo 3164691.
            # Do not infer the physical particle masses from generator identities.
            vec = np.stack((pt*np.cosh(rap), pt*np.cos(phi), pt*np.sin(phi), pt*np.sinh(rap)), axis=1)
            vec = vec.astype(np.float32)
            if not np.isfinite(vec).all() or (vec[:, 0] <= 0).any():
                raise ValueError("Invalid massless four-vector")
            p4.append(vec)
            extra.append(map_pdgid_to_qg_exp(pid))
        del x

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".h5.tmp")
    with h5py.File(tmp, "w") as dst:
        dst.create_dataset("offsets", data=np.r_[0, np.cumsum(np.concatenate(counts))], dtype="int64")
        dst.create_dataset("p4", data=np.concatenate(p4), dtype="float32")
        dst.create_dataset("extra_scalars", data=np.concatenate(extra), dtype="float32")
        dst.create_dataset("labels", data=np.concatenate(labels), dtype="int64")
        dst.attrs["dataset"] = source
    tmp.replace(target)


def prepare_jetclass_split(data_dir: str | Path, split: str) -> Path:
    """Prepare a verified archive independently, including validation-only source checks."""
    root = Path(data_dir) / "jetclass_10m"
    name, layout = PANELS[split]
    # Pinned identifiers from https://zenodo.org/api/records/6619768.
    expected = {
        "train": "de4fd2dca2e68ab3c85d5cfd3bcc65c3",
        "val": "7235ccb577ed85023ea3ab4d5e6160cf",
        "test": "64e5156d26d101adeb43b8388207d767",
    }[split]
    dest = root / "csr" / f"{split}.csr.h5"
    if dest.exists():
        validate_cache(dest, layout, expected)
        return dest
    archive = root / "raw" / name
    if archive.is_file():
        if md5_file(archive) != expected:
            raise ValueError(f"{name} differs from the Zenodo archive")
    else:
        info = fetch_zenodo_files(ZENODO_RECORDS["jetclass"])[name]
        if info["md5"] != expected:
            raise ValueError(f"Unknown source revision for {name}")
        download_stream(info["url"], archive, expected_md5=expected, desc=f"JetClass {split}")
    return convert_archive(archive, dest, layout, expected)


def prepare_jetclass_10m_dataset(data_dir: str | Path) -> dict[str, Path]:
    """Use training part 0, the fixed validation prefixes and the entire test archive."""
    return {split: prepare_jetclass_split(data_dir, split) for split in PANELS}


def download_omnilearned_checkpoint(pretrained_dir: str | Path, size: str = "s") -> Path:
    """Download official NERSC `OmniLearned` pretrained checkpoint (`s`, `m`, or `l`)."""
    if size not in OMNILEARNED_FILES:
        raise ValueError(f"Unknown OmniLearned size '{size}'. Choose from 's', 'm', 'l'.")
    fname = OMNILEARNED_FILES[size]
    dest = Path(pretrained_dir) / fname
    url = f"{OMNILEARNED_BASE_URL}/{fname}"
    return download_stream(url, dest, desc=f"OmniLearned-{size}")
