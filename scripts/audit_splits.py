"""Verify the Zenodo files, reconstruct CSR content and make a reproducible exclusion panel.

Run on the original raw + converted data. See reports/reviews/independent-protocol.md.
Only masks, labels and test masses (no constituent arrays) are exported.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  # registers the Top source compression filters
import numpy as np

from collider_ml.data.download import fetch_zenodo_files
from collider_ml.evaluation.evidence import SPLITS, digest, exclusion_masks, fingerprints
from collider_ml.utils import atomic_write_json, load_project_env

OUTPUT = Path("results/frozen")
RECORDS = {"top": 2603256, "qg_exp": 3164691}


def top_chunks(path):
    """Check all column names, excluding ttv and all four truth components."""
    with h5py.File(path) as raw:
        table = raw["table/table"]
        columns = re.findall(r"S'([^']+)'", table.attrs["values_block_0_kind"].decode())
        expected = [f"{axis}_{i}" for i in range(200) for axis in ("E", "PX", "PY", "PZ")]
        if columns[:800] != expected or len(columns) != 804:
            raise ValueError(f"{path}: unexpected constituent ordering")
        if re.findall(r"S'([^']+)'", table.attrs["values_block_1_kind"].decode()) != [
            "ttv",
            "is_signal_new",
        ]:
            raise ValueError("Unexpected target schema")
        for i in range(0, len(table), 10_000):
            rows = table[i : i + 10_000]
            yield (
                rows["values_block_0"][:, :800].reshape(-1, 200, 4),
                rows["values_block_1"][:, 1],
                None,
            )


def qg_chunks(path, pid_counts):
    """Independently implement the local massless approximation and charge convention."""
    with np.load(path, allow_pickle=False) as raw:
        x, y = raw["X"], raw["y"]
        for i in range(0, len(y), 10_000):
            block = x[i : i + 10_000].astype(float)
            pt, rap, phi, pid = block.transpose(2, 0, 1)
            p4 = np.stack(
                (pt * np.cosh(rap), pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(rap)), -1
            )
            ids = pid[pt > 0].astype(int)
            values, counts = np.unique(ids, return_counts=True)
            pid_counts.update(dict(zip(values.tolist(), counts.tolist(), strict=True)))
            species = abs(ids)
            charged = np.isin(species, [211, 321, 2212])
            neutral = ~np.isin(species, [11, 13, 22]) & ~charged
            charge = np.sign(ids) * (charged.astype(int) - np.isin(species, [11, 13]))
            extra = np.column_stack(
                (species == 22, charged, neutral, species == 11, species == 13, charge)
            )
            yield p4.astype("f4"), y[i : i + 10_000], extra


def verify_split(root, split, files, manifest, pid_counts, raw_dir=None):
    """Stream source rows and verify every converted constituent, count and label."""
    keys, bins, capped, labels, masses = [], [], [], [], []
    row = 0
    lengths = []
    with h5py.File(root / "csr" / f"{split}.csr.h5") as csr:
        for name in files:
            path = (raw_dir if raw_dir is not None else root / "raw") / name
            if digest(path, "md5") != manifest[name]:
                raise ValueError(f"Zenodo MD5 mismatch: {path}")
            chunks = top_chunks(path) if root.name == "top" else qg_chunks(path, pid_counts)
            for x, y, extra in chunks:
                end = row + len(y)
                offsets = csr["offsets"][row : end + 1]
                sl = slice(offsets[0], offsets[-1])
                valid = x[:, :, 0] > 0
                counts = valid.sum(axis=1)
                p4 = x[valid]
                np.testing.assert_array_equal(np.diff(offsets), counts)
                np.testing.assert_array_equal(csr["labels"][row:end], y)
                np.testing.assert_array_equal(csr["p4"][sl], p4)
                if extra is not None:
                    np.testing.assert_array_equal(csr["extra_scalars"][sl], extra)
                if min(counts) < 1:
                    raise ValueError("Empty event")
                lengths.append(counts)
                labels.append(y.copy())
                off = offsets - offsets[0]
                exact, rounded = fingerprints(p4, off)
                keys.append(exact)
                bins.append(rounded)
                # Reuse full keys except for jets affected by the cap.
                cut = rounded.copy()
                total = np.add.reduceat(p4.astype(float), off[:-1], axis=0)
                for j in np.flatnonzero(counts > 128):
                    jet = p4[off[j] : off[j + 1]]
                    idx = np.argsort(-np.square(jet[:, 1:3]).sum(1), kind="stable")[:128]
                    cut[j] = fingerprints(jet[idx], np.array([0, 128]))[1][0]
                    total[j] = jet[idx].sum(0, dtype=float)
                capped.append(cut)
                masses.append(np.sqrt(np.maximum(0, np.square(total) @ [1, -1, -1, -1])))
                row = end
        if row != len(csr["labels"]) or offsets[-1] != len(csr["p4"]):
            raise ValueError("Partial coverage")
    return tuple(np.concatenate(arr) for arr in (keys, bins, capped, labels, lengths, masses))


def audit(root, record, *, raw_dir=None, output=OUTPUT):
    """Produce split-level counts and a mask for every archived post hoc analysis."""
    metadata = fetch_zenodo_files(record)
    qg = ["QG_jets.npz"] + [f"QG_jets_{i}.npz" for i in range(1, 20)]
    files = [[f"{s}.h5"] for s in SPLITS] if root.name == "top" else [qg[:16], qg[16:18], qg[18:]]
    checksums = {name: metadata[name]["md5"] for group in files for name in group}
    report = {"record": record, "source_md5": checksums, "splits": {}}
    pid_counts = Counter()
    data = []
    for split, group in zip(SPLITS, files, strict=True):
        print(f"Auditing {root.name}/{split}", flush=True)
        data.append(verify_split(root, split, group, checksums, pid_counts, raw_dir))
        keys, bins, capped, y, n, mass = data[-1]
        report["splits"][split] = {
            "class_counts": np.bincount(y.astype(int)).tolist(),
            "over_128": int((n > 128).sum()),
            "max_length": int(n.max()),
            "ordered_p4_sha256": hashlib.sha256(keys.tobytes()).hexdigest(),
            "length_mean_by_class": [float(n[y == i].mean()) for i in (0, 1)],
        }
    report["pdg_ids"] = {str(k): v for k, v in sorted(pid_counts.items())}
    all_y = np.concatenate([d[3] for d in data])
    panel = {"test_mass": mass, "test_length": n, "val_y": data[1][3], "test_y": data[2][3]}
    for i, method in enumerate(("exact", "rounded", "capped_rounded")):
        ids = [d[i] for d in data]
        masks, counts = exclusion_masks(ids)
        together = np.concatenate(ids)
        counts["conflicting_keys"] = len(np.intersect1d(together[all_y == 0], together[all_y == 1]))
        report[method] = counts
        if method == "rounded":
            panel.update(val_keep=masks[1], test_keep=masks[2], test_train=np.isin(ids[2], ids[0]))
            for size in (1024, 2000, 10_000):
                counts[f"test_prefix_{size}_excluded"] = int((~masks[2][:size]).sum())
                counts[f"test_prefix_{size}_positive"] = int(data[2][3][:size].sum())
    if root.name == "top":
        train_y = data[0][3]
        shuffled = np.random.default_rng(1337).permutation(train_y)
        report["shuffle_train"] = {
            "agreement": float(np.mean(shuffled == train_y)),
            "correlation": float(np.corrcoef(shuffled, train_y)[0, 1]),
        }
    dest = output / f"{root.name}.npz"
    np.savez_compressed(dest, **panel)
    report["panel_sha256"] = digest(dest)
    print(root.name, report["rounded"], flush=True)
    return report


if __name__ == "__main__":
    base = Path(load_project_env()["DATA_DIR"])
    OUTPUT.mkdir(exist_ok=True)
    result = {key: audit(base / key, value) for key, value in RECORDS.items()}
    atomic_write_json(OUTPUT.parent / "_split_audit.json", result)
