"""Verify the frozen Herwig challenge and all four overlap checks before model use.

Without --prepare this requires only the public numerical evidence.
See reports/reviews/generator-plan.md. The new data never enter a training path.
"""

import argparse
import logging
from collections import Counter
from pathlib import Path

import numpy as np

from collider_ml.evaluation.evidence import SPLITS, digest
from collider_ml.evaluation.generator_inputs import (
    FILES,
    exclusion_union,
    membership,
    restore_keys,
    verified_inputs,
)
from collider_ml.evaluation.qg_followup import DIRECTORY
from collider_ml.evaluation.qg_records import input_record


def source_check(folder):
    """Check the official digests, then compare the independently rebuilt arrays with the cache."""
    from audit_splits import verify_split

    from collider_ml.data.download import convert_qg_files, download_stream, fetch_zenodo_files

    home = folder/"qg_herwig"
    path = home/"csr/test.csr.h5"
    manifest = fetch_zenodo_files(3066475)
    sources, hashes = [], {}
    for filename, (size, checksum) in FILES.items():
        remote = manifest[filename]
        if (remote["size"], remote["md5"]) != (size, checksum):
            raise ValueError(f"Unknown source for {filename}")
        local = home/"raw"/filename
        if not local.exists():
            download_stream(remote["url"], local, expected_md5=checksum)
        if local.stat().st_size != size or digest(local, "md5") != checksum:
            raise ValueError(f"Unexpected bytes in {filename}")
        sources.append(local)
        hashes[filename] = checksum
        with np.load(local, allow_pickle=False) as raw:
            y = raw["y"]
            if y.shape != (100_000,) or [(y == i).sum() for i in (0, 1)] != [50_000, 50_000]:
                raise ValueError("Check file identity and class counts")
    if not path.exists():
        convert_qg_files(sources, path, "qg_herwig_zenodo_3066475")
    ids = Counter()
    checked = verify_split(home, "test", list(FILES), hashes, ids)
    return path, checked, {str(k): int(n) for k, n in sorted(ids.items())}


def kinematics(data):
    """Uncapped sums in the massless approximation can differ from generator-level cuts."""
    if data.extra_scalar_dim != 6:
        raise ValueError("Expected the same PID and charge features")
    p = np.add.reduceat(data.p4_flat, data.offsets[:-1], axis=0, dtype=np.float64)
    pt = np.hypot(p[:, 1], p[:, 2])
    rapidity = np.abs(np.arctanh(p[:, 3]/p[:, 0]))
    if not np.isfinite(rapidity + pt).all():
        raise ValueError("Cannot reconstruct jet kinematics")
    return pt, rapidity


def prepare():
    """Compare every Herwig jet to each Pythia split, with the frozen source digests."""
    from collider_ml.data.datasets import QG_CODES, CSRJetDataset
    from collider_ml.evaluation.control_records import save_arrays
    from collider_ml.pipeline import _panel_digest
    from collider_ml.publication.data import read
    from collider_ml.utils import atomic_write_json, load_project_env

    folder = Path(load_project_env()["DATA_DIR"])
    expected = input_record()
    sources = {"record": 3066475, "source": {k: list(v) for k, v in FILES.items()}, "pythia": expected}
    path, original, ids = source_check(folder)
    if not set(map(int, ids)) <= set(QG_CODES)-{0}:
        raise ValueError("Unknown particle identity in the external sample")
    sources["particle_counts"] = ids
    logging.info("Verified every converted Herwig input against Zenodo 3066475")
    arrays, keys = {}, {"exact": {}, "rounded": {}}
    for split in (*SPLITS, "herwig"):
        src = path if split == "herwig" else folder/f"qg_exp/csr/{split}.csr.h5"
        data = CSRJetDataset.from_csr_h5(src, max_constituents=128)
        bound = _panel_digest(data)
        if split != "herwig" and bound != expected[split]:
            raise ValueError(f"Different Pythia inputs in {split}")
        raw, sparse = membership(data)
        for tag, values in raw.items():
            keys[tag][split] = values
        arrays.update({split+"_"+tag: v for tag, v in sparse.items()})
        if split in ("test", "herwig"):
            arrays[split+"_pt"], arrays[split+"_abs_y"] = kinematics(data)
        if split == "herwig":
            sources["herwig"] = bound
            arrays.update(labels=data.labels, length=np.diff(data.offsets), mass=original[5])
            np.testing.assert_array_equal(arrays["labels"], original[3])
            np.testing.assert_array_equal(arrays["length"], original[4])
        logging.info("Checked ordered features and fingerprints for %s on %d jets", split, len(data))
        del data
    tables = restore_keys(keys, arrays)
    # Independent stable sort in verify_split must give the same capped momentum set.
    for tag, values in zip(("exact", "rounded", "capped_rounded"), original[:3], strict=True):
        np.testing.assert_array_equal(tables[tag][-1], values)
    keep, sources["overlap"] = exclusion_union(tables)
    arrays["keep"] = keep
    sources["class_counts"] = np.bincount(arrays["labels"][keep], minlength=2).tolist()
    if min(sources["class_counts"]) < 2:
        raise ValueError("Too few jets in one class")
    hashes = {}
    for tag, record in keys.items():
        dest = DIRECTORY/f"generator_{tag}.npz"
        save_arrays(dest, **record)
        hashes[tag] = digest(dest)
    sample = DIRECTORY/"herwig_inputs.npz"
    save_arrays(sample, **arrays)
    sources["arrays"] = {**hashes, "herwig_inputs": digest(sample)}
    record = DIRECTORY/"herwig_inputs.json"
    if record.exists() and read("qg_followup/herwig_inputs") != sources:
        raise ValueError("Inconsistent source verification")
    atomic_write_json(record, sources)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Download and verify the specified source files")
    if parser.parse_args().prepare:
        prepare()
    summary, panel = verified_inputs(recheck_keys=True)
    logging.info("Retained %d of %d external jets, classes %s",
                 panel["keep"].sum(), len(panel["keep"]), summary["class_counts"])
