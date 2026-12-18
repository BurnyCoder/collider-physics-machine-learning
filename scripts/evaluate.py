"""CLI entrypoint for evaluating a frozen checkpoint and running physics diagnostics."""

from __future__ import annotations

import argparse

from collider_ml.pipeline import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a frozen collider-ml checkpoint from YAML config.")
    parser.add_argument("--config", required=True, help="Path to YAML experiment configuration.")
    parser.add_argument("--run-id", type=str, default=None, help="Optional run_id override.")
    args = parser.parse_args()

    overrides = {"run_id": args.run_id} if args.run_id else None
    run_experiment(args.config, eval_only=True, resume=False, overrides=overrides)


if __name__ == "__main__":
    main()
