"""Reproduce the paired Top readout differences using archived predictions only."""

import argparse
import logging

from collider_ml.evaluation.paired_probes import FILE, report, verified
from collider_ml.utils import atomic_write_json

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write the initial result if absent")
    if parser.parse_args().write and not FILE.exists():
        atomic_write_json(FILE, report())
    summary = verified()
    logging.info("Verified %d paired Top estimates from %d ordinary row draws",
                 sum(map(len, summary["pairs"].values())), summary["draws"])
