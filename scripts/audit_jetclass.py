"""Rebuild or check the validation-only JetClass source diagnostic from Zenodo 6619768.

This reads the official validation archive even when a converted file already exists.
It does not access training, test or any model and produces no tagging score.
"""

import logging
from pathlib import Path

from collider_ml.data.download import prepare_jetclass_split
from collider_ml.evaluation.evidence import digest
from collider_ml.evaluation.jetclass import verify_conversion
from collider_ml.utils import atomic_write_json, load_project_env


def main():
    """Compare every retained value and count the full archive's one-hot labels."""
    logging.basicConfig(format="%(asctime)s | %(message)s", level=logging.INFO)
    base = Path(load_project_env()["DATA_DIR"])
    name = "JetClass_Pythia_val_5M.tar"
    source = base / "jetclass_10m" / "raw" / name
    logging.info("Checking the JetClass validation cache and official archive")
    cache = prepare_jetclass_split(base, "val")
    if not source.is_file():
        raise FileNotFoundError(f"Retain the original {name} in the raw directory for this check")
    checksum = digest(source, "md5")
    if checksum != "7235ccb577ed85023ea3ab4d5e6160cf":
        raise ValueError(f"{name} differs from https://zenodo.org/api/records/6619768")
    logging.info("Verifying all validation truth branches and the retained particle arrays")
    record = verify_conversion(source, cache)
    record.update(archive=name, source_md5=checksum, record="https://zenodo.org/records/6619768")
    atomic_write_json(Path("results/_jetclass_audit.json"), record)
    logging.info("Validation source check complete. %s", record)


if __name__ == "__main__":
    main()
