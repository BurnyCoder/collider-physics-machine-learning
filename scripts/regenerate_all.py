"""Rebuild the scientific publication from repository evidence, with no training or upload."""

import argparse
import logging

from collider_ml.publication import (
    cards,
    control_reports,
    figures,
    manuscript,
    replay,
    reports,
    score_conventions,
)
from collider_ml.publication.data import load_study, publish_site


def main():
    """Reject incomplete evidence before changing any tables, figures or manuscript."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-pdf", action="store_true", help="Write TeX but skip pdflatex and BibTeX."
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    logging.info("Checking frozen panels, selected checkpoints, recipes and contrasts")
    study = load_study()
    score_conventions.render(study)
    replay.render(study)
    control_reports.render(study)
    reports.render(study)
    cards.render(study)
    # Encoding rejects missing numeric data represented as JavaScript NaN or Infinity.
    publish_site(study)
    logging.info("Rendering measured curves, paired comparisons, examples and diagrams")
    figures.render(study)
    logging.info("Rebuilding manuscript tables and macros")
    manuscript.render(study, skip_pdf=args.skip_pdf)
    logging.info("Publication complete. PDF compiled in this run = %s", not args.skip_pdf)


if __name__ == "__main__":
    main()
