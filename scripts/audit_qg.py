"""Training, one frozen assessment, or CPU reanalysis of the same-width QG follow-up.

Publish the validation selection and verify its weights before assessment.
See reports/reviews/qg-comparison-plan.md and docs/reproducibility.md.
"""

import argparse
import logging
from pathlib import Path
from time import perf_counter

from collider_ml.evaluation.evidence import digest
from collider_ml.evaluation.qg_assessment import assess
from collider_ml.evaluation.qg_followup import DIRECTORY, RUN, configuration, verify_inputs
from collider_ml.evaluation.qg_records import verify_fit
from collider_ml.utils import atomic_write_json, load_project_env, seed_everything, setup_logger


def evaluate(env, logger, out, record):
    """Reuse the ordinary evaluation procedure with an extra pre-inference identity check."""
    import numpy as np
    import torch

    from collider_ml.evaluation.control_records import save_arrays
    from collider_ml.evaluation.paired_probes import slim_predictions
    from collider_ml.evaluation.reproduction import replay_boosts
    from collider_ml.pipeline import (
        build_model_phase,
        evaluate_and_diagnose_phase,
        prepare_data_phase,
    )
    from collider_ml.training.control_fit import code_version, state_hash

    home = Path(env["CHECKPOINT_DIR"]) / RUN
    weights = home / "model_weights.pt"
    checkpoint = home / "best.pt"
    started = home / "assessment-started.json"
    if any(path.exists() for path in (started, out/"assessment.json", out/"predictions.npz", out/"diagnostics.npz")):
        raise FileExistsError("Keep the first assessment. Use score or recompute for analysis of existing results")
    if not torch.cuda.is_available():
        raise ValueError("This assessment uses the same FP32 CUDA device")
    if digest(checkpoint) != record["checkpoint_sha256"] or digest(weights) != record["weights_sha256"]:
        raise ValueError("The chosen state has changed")
    cfg = configuration()
    seed_everything(cfg["seed"])
    data = prepare_data_phase(cfg, env, logger)
    verify_inputs(data, record["inputs"], fit_only=False)
    model = build_model_phase(cfg, data, env, logger)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    if state_hash(model) != record["selected_state"]:
        raise ValueError("Inference release differs from chosen state")
    # Compare against the trusted local trainer file, never deserialize an external optimizer.
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    torch.testing.assert_close(saved["model_state"], model.state_dict(), rtol=0, atol=0)
    del saved
    torch.cuda.reset_peak_memory_stats()
    code = code_version()
    atomic_write_json(started, {"checkpoint": digest(checkpoint), "code": code})
    start = perf_counter()
    diagnostics = {}
    result = evaluate_and_diagnose_phase(
        model, checkpoint, data, cfg, logger, train_summary=record, checkpoint_dir=env["CHECKPOINT_DIR"],
        diagnostics=diagnostics,
    )
    result["best_checkpoint"] = "best.pt"
    result["evaluation_code"] = code
    # This comes last because converting the model to double changes the in-memory dtype.
    # Compare against a separately computed FP32 sweep on the same prefix before conversion.
    batches = list(data["boost_loader"])
    device = torch.device("cuda")
    logger.info("Checking the original Pythia joint sweep and its double precision counterpart")
    single, _ = replay_boosts(model, batches, device, torch.float32, True)
    np.testing.assert_array_equal(single, diagnostics["joint_spurions"])
    diagnostics["joint_double"], result["joint_double"] = replay_boosts(model, batches, device, torch.float64, True)
    logger.info("Checking the original Pythia readouts and fitting their fixed-penalty controls")
    diagnostics.update(slim_predictions(diagnostics, result["linear_probes"]))
    result["assessment_seconds"] = round(perf_counter() - start, 3)
    result["assessment_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    predictions = home / "predictions.npz"
    if digest(predictions) != result["provenance"]["predictions_sha256"]:
        raise ValueError("Prediction archive changed after inference")
    with (out / "predictions.npz").open("xb") as target:
        target.write(predictions.read_bytes())
    # This upstream global-token wrapper returns the very same scalar channels
    # for both readout labels. Do not count them as separate observations.
    for split in ("val", "test"):
        np.testing.assert_array_equal(diagnostics.pop(split+"_scalar"), diagnostics[split])
    save_arrays(out/"diagnostics.npz", **diagnostics)
    result["diagnostics_sha256"] = digest(out/"diagnostics.npz")
    atomic_write_json(out / "assessment.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", choices=("fit", "evaluate", "score", "recompute"), default="recompute")
    parser.add_argument("--out", type=Path, default=DIRECTORY)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    if args.phase in ("fit", "evaluate"):
        env = load_project_env()
        logger, _ = setup_logger("collider_ml", log_dir=env["LOGS_DIR"], run_id=RUN)
    if args.phase == "fit":
        from collider_ml.training.qg_fit import fit

        picked = fit(env, logger, args.out)
        logger.info("Frozen step %d, weight digest %s", picked["best_step"], picked["weights_sha256"])
        return
    record = verify_fit(args.out, replay_sampler=True)
    if args.phase == "evaluate":
        evaluate(env, logger, args.out, record)
    if args.phase == "recompute" and not (args.out / "assessment.json").exists():
        logging.info("Verified the validation selection. Assessment pending.")
        return
    result, _ = assess(args.out, write=args.phase != "recompute", recompute=True, fit=record)
    logging.info("Verified %d shared jets and %d paired draws", result["n"], result["draws"])
    logging.info("M4a minus slim, raw log loss %s", result["paired"]["nll"])


if __name__ == "__main__":
    main()
