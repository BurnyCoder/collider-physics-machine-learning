"""Run one stage of a specified shuffled-label diagnostic, or check its saved arrays."""

import argparse
import logging
from pathlib import Path

from collider_ml.evaluation.control_records import DIRECTORY, check_record
from collider_ml.evaluation.controls import CELLS, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", type=int, choices=range(1, len(CELLS) + 1))
    parser.add_argument("--out", type=Path, default=DIRECTORY)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--fit", action="store_true")
    stage.add_argument("--assess", action="store_true")
    stage.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    if args.recompute:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
        cells = (
            [args.cell]
            if args.cell
            else [
                i for i in range(1, len(CELLS) + 1) if (args.out / f"{identity(i)}.json").exists()
            ]
        )
        if not cells:
            parser.error("No published controls in this directory")
        for cell in cells:
            record = check_record(cell, args.out, resample=True)
            logging.info("Verified %s including B = %s", identity(cell), "assessment" in record)
        return
    if args.cell is None:
        parser.error("--cell is required for a fit or assessment")

    import torch

    from collider_ml.training.control_fit import assess, fit
    from collider_ml.utils import load_project_env, setup_logger

    if not torch.cuda.is_available():
        parser.error("The fixed C1a recipe requires CUDA. Use --recompute on CPU.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    env = load_project_env()
    logger, _ = setup_logger("control", env["LOGS_DIR"], identity(args.cell))
    action = fit if args.fit else assess
    action(args.cell, env, args.out, logger)


if __name__ == "__main__":
    main()
