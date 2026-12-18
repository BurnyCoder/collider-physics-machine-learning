"""CLI entrypoint for training and evaluating a preregistered collider-ml YAML experiment."""

from __future__ import annotations

import argparse

from collider_ml.pipeline import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a collider-ml model from YAML config.")
    parser.add_argument("--config", required=True, help="Path to YAML experiment configuration.")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed override.")
    parser.add_argument("--run-id", type=str, default=None, help="Optional run_id override.")
    parser.add_argument("--no-resume", action="store_true", help="Start fresh instead of resuming latest.pt.")
    args = parser.parse_args()

    overrides = {}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.run_id is not None:
        overrides["run_id"] = args.run_id

    run_experiment(args.config, eval_only=False, resume=not args.no_resume, overrides=overrides)


if __name__ == "__main__":
    main()
