"""Fit one early validation cell or recompute every available cell and contrast.

The read-only default requires just the public arrays. A fit uses Top train/val
only, as fixed in reports/reviews/early-factorial-plan.md.
"""

import argparse
import logging
from pathlib import Path

from collider_ml.evaluation.factorial import DIRECTORY, config, schedule
from collider_ml.evaluation.factorial_records import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=int, choices=range(1, len(schedule()) + 1), metavar="CELL")
    parser.add_argument("--out", type=Path, default=DIRECTORY)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    if args.fit is not None:
        from collider_ml.training.factorial_fit import fit
        from collider_ml.utils import load_project_env, setup_logger

        env = load_project_env()
        logger, _ = setup_logger("collider_ml", log_dir=env["LOGS_DIR"], run_id=config(args.fit)["run_id"])
        fit(args.fit, env, logger, args.out)
    else:
        results = verify(args.out, recheck_keys=True)
        a = results["analysis"]
        logging.info("Verified %d fits in %d complete blocks", len(results["cells"]), a["complete_blocks"])
        logging.info("Loss contrasts in nats %s", a["contrasts"])
        logging.info("Two-sided sign tests with Holm correction %s", a["tests"])
        extra = results["sensitivity"]
        logging.info("Common subset class counts %s, descriptive contrasts %s",
                     extra["exposure"]["kept"], extra["contrasts"])


if __name__ == "__main__":
    main()
