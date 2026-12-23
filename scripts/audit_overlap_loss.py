"""Archive the planned comparison once and check it on subsequent invocations."""

import logging

from collider_ml.evaluation.overlap_records import RECORD, compute, verified
from collider_ml.utils import atomic_write_json

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    if not RECORD.exists():
        atomic_write_json(RECORD, compute())
    report = verified()
    logging.info("Recomputed all %d classifiers and validation groups %s",
                 len(report["test"]["values"]), report["validation"]["matching"])
