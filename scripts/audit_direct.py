"""Recompute the complete paired Top comparison, without access to training or weights."""

import argparse
import logging

import numpy as np

from collider_ml.evaluation.control_records import save_arrays
from collider_ml.evaluation.direct import ARCHIVE, simulate, summarize, verified
from collider_ml.evaluation.evidence import digest
from collider_ml.publication.data import RESULTS
from collider_ml.utils import atomic_write_json

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true", help="repeat every draw, retaining the release")
    args = parser.parse_args()
    path = RESULTS / "_direct.json"
    if not path.exists():
        values = simulate()
        result = summarize(values)
        save_arrays(ARCHIVE, **values)
        atomic_write_json(path, {**result, "draws_sha256": digest(ARCHIVE)})
    elif args.recompute:
        with np.load(ARCHIVE, allow_pickle=False) as archive:
            for k, v in simulate().items():
                np.testing.assert_allclose(v, archive[k], rtol=1e-12, atol=1e-13)
    checked = verified()
    logging.info("Verified %d pairs per panel across %d fields", len(checked["full"]), len(checked["fields"]))
