"""CLI entrypoint for evaluating a frozen checkpoint and running physics diagnostics."""

from __future__ import annotations

import argparse

from collider_ml.pipeline import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a frozen collider-ml checkpoint from YAML config.")
    parser.add_argument("--config", required=True, help="Path to YAML experiment configuration.")
    parser.add_argument("--run-id", type=str, default=None, help="Optional run_id override.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional explicit checkpoint .pt path.")
    args = parser.parse_args()

    overrides = {}
    if args.run_id:
        overrides["run_id"] = args.run_id
    if args.checkpoint:
        overrides["eval_checkpoint"] = args.checkpoint
    run_experiment(args.config, eval_only=True, resume=False, overrides=overrides or None)


if __name__ == "__main__":
    main()
