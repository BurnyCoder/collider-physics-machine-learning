"""Recheck both definitions on the original probe prefixes. No classifier or curve fitting."""

import argparse
import io
import logging
import subprocess
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from collider_ml.data.datasets import CSRJetDataset
from collider_ml.evaluation.control_records import load_arrays, save_arrays
from collider_ml.evaluation.diagnostics import probe_targets
from collider_ml.evaluation.evidence import digest
from collider_ml.evaluation.probe_check import PREFIX, SUBSTRUCTURE, TAUS, fastjet_observables
from collider_ml.pipeline import _panel_digest
from collider_ml.publication.data import RESULTS, read
from collider_ml.utils import atomic_write_json, load_project_env


def reference(ds, radius, command):
    """Use a round-trip representation of the exact capped four-vectors, one input jet per row."""
    lines = []
    for i in range(SUBSTRUCTURE):
        p = ds.get_p4_slice(i)
        if p.shape[1] != 4 or p.dtype != np.float32 or not np.isfinite(p).all():
            raise ValueError(f"Unexpected four-vector input at {i}")
        # float32 values round trip exactly in double precision via 17 significant digits.
        fields = " ".join(f"{float(x):.17g}" for x in p.ravel())
        lines.append(f"{i} {radius} {len(p)} {fields}\n")
    output = subprocess.run(
        command, input="".join(lines).encode("ascii"), stdout=subprocess.PIPE, check=True
    )
    return fastjet_observables(np.loadtxt(io.BytesIO(output.stdout)), SUBSTRUCTURE)


def main():
    """Verify all panels using the release's ordered input digests before taking prefixes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastjet", required=True, help="Native or WSL relative reference executable")
    parser.add_argument("--wsl", help="WSL distribution to use for the executable")
    parser.add_argument("--out", type=Path, default=Path("tmp/probes"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    env = load_project_env()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    command = (["wsl.exe", "-d", args.wsl, "--"] if args.wsl else []) + [args.fastjet]
    result = {"panels": {}, "reference_source": digest(Path(__file__).with_name("fastjet_tau.cc"))}
    arrays = {}
    for task, key, radius in (("top", "M2v3", 0.8), ("qg_exp", "M4a", 0.4)):
        record = read(f"replay/{key}")
        for split in ("val", "test"):
            name = task + "-" + split
            file = Path(env["DATA_DIR"]) / task / "csr" / (split + ".csr.h5")
            ds = CSRJetDataset.from_csr_h5(file, max_constituents=128)
            panel = _panel_digest(ds)
            if panel != record[split]["panel_sha256"]:
                raise ValueError(f"Unknown panel {name}")
            masks = load_arrays(RESULTS / f"frozen/{task}.npz", read("_split_audit")[task]["panel_sha256"])
            np.testing.assert_array_equal(ds.labels, masks[f"{split}_y"])
            logging.info("Verified %s, comparing the local and FastJet definitions", name)
            raw = probe_targets(ds, PREFIX, radius)
            ref = reference(ds, radius, command)
            report = {"radius": radius, "panel_sha256": panel, "targets": {}}
            for target in TAUS:
                x, y = raw[target], ref["kt_" + target]
                diff = np.abs(x - y)
                report["targets"][target] = {
                    "n": len(diff), "mae": float(diff.mean()), "max": float(diff.max()),
                    "spearman": float(spearmanr(x, y).statistic),
                }
            result["panels"][name] = report
            for target, values in (raw | ref).items():
                arrays[name + "-" + target] = values
            del ds
    path = args.out / "observables.npz"
    save_arrays(path, **arrays)
    result["arrays_sha256"] = digest(path)
    atomic_write_json(args.out / "observables.json", result)
    logging.info("Verified and saved %d ordered target vectors", len(arrays))


if __name__ == "__main__":
    main()
