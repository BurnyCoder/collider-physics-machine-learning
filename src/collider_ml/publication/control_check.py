"""Verify the control replay against the immutable selection and assessment records."""

import math
import re

import numpy as np
from sklearn.metrics import roc_auc_score

from collider_ml.evaluation.control_records import DIRECTORY, load_arrays
from collider_ml.evaluation.control_replay import compare_step
from collider_ml.evaluation.controls import CELLS, STEPS
from collider_ml.evaluation.evidence import binary_scores
from collider_ml.evaluation.reproduction import restore

from .data import read


def validate_cell(r, result, deltas, labels, folder, steps):
    """Reconstruct every changed prediction and repeat the two first-batch comparisons."""
    run = r["run_id"]

    def arrays(name):
        return load_arrays(folder / name, r["arrays"][name])

    if result["weights_sha256"] != r["weights_sha256"]:
        raise ValueError(f"{run} weights differ from the diagnostic run")
    c = r["config"]
    first = result["first"]
    t = c["training"]
    n = t["batch_size"] * t["grad_accum_steps"]
    ids = arrays(f"order-{c['seed']}.npz")["order"][:n]
    perm = arrays(f"perm-{c['data']['control_seed']}.npz")["perm"]
    log = next(e for e in r["events"] if e["step"] == 1 and "loss_ce" in e)
    keys = ("assigned", "original")
    compared = compare_step(log, {
        k: {j: first[k][j] for j in ("loss_ce", "grad_norm", "identity_error")} for k in keys
    })
    if (
        len(ids) != n or first["n"] != n
        or first["different_targets"] != np.count_nonzero(labels[ids] != labels[perm[ids]])
        or first["logged"] != {k: log[k] for k in ("loss_ce", "grad_norm")}
        or any(first[k] != expected for k, expected in compared.items())
    ):
        raise ValueError(f"Inconsistent first step for {run}")

    panels = result["panels"]
    if set(panels) != {"assessment", "selection"} or not 0 <= result["max_mass_error_gev"] < math.inf:
        raise ValueError("Both panels and their mass comparison are required")
    for name, states in panels.items():
        data = arrays(f"{run}-{name}.npz")
        if set(states) != set(map(str, steps)):
            raise ValueError(f"Missing control state for {run} on {name}")
        for i, step in enumerate(steps):
            raw = data["logits"][i]
            check = states[str(step)]
            prefix = f"{run}-{name}-{step}"
            replay = restore(raw, deltas.pop(f"{prefix}-rows"), deltas.pop(f"{prefix}-logits"), check)
            for key, scores in (("saved_auc", raw), ("replayed_auc", replay)):
                auc = roc_auc_score(data["targets"], binary_scores(scores))
                if not math.isclose(auc, check[key], rel_tol=0, abs_tol=1e-14):
                    raise ValueError(f"Incorrect {key} for {prefix}")


def verified_replay(records, labels, repo):
    """Permit unfinished verification, reject a partial or inconsistent published analysis."""
    if not (DIRECTORY / "replay.json").exists():
        return None
    data = read("controls/replay")
    if (
        data["repo"] != repo or not re.fullmatch(r"[a-f0-9]{40}", data["revision"])
        or len(records) != len(CELLS) or set(data["runs"]) != {r["run_id"] for r in records}
    ):
        raise ValueError("Missing or incomplete source of control verification")
    deltas = load_arrays(DIRECTORY / "replay.npz", data["deltas_sha256"])
    for r in records:
        validate_cell(r, data["runs"][r["run_id"]], deltas, labels, DIRECTORY, STEPS)
    if deltas:
        raise ValueError("Unexpected control replay files")
    return data


def replay_summary(c):
    """Distinguish a replay of logits from evidence for the targets driving one update."""
    data = c["replay"]
    if not data:
        return ""
    runs = list(data["runs"].values())
    status = [r["first"]["status"] for r in runs]
    states = [s for r in runs for group in r["panels"].values() for s in group.values()]
    return (
        f"On the first optimizer batch, only the shuffled labels matched both logged loss and "
        f"gradient norm within tolerance in {status.count('assigned only')}/{len(runs)} fits. "
        f"Both assignments matched in {status.count('ambiguous')}, and the shuffled targets "
        f"missed at least one tolerance in {status.count('inspect')}. "
        f"Replaying the released states on A and B reproduced both logits exactly for "
        f"{sum(x['same_rows'] for x in states):,} of {sum(x['n'] for x in states):,} predictions "
        f"with {sum(x['changed_decisions'] for x in states):,} class changes. "
        "Jets recur across states. This check cannot certify the targets of every update or the historical fit."
    )


def replay_details(c):
    """Report assigned and original labels, including comparisons that fail both checks."""
    from .tables import table

    data = c["replay"]
    if not data:
        return []
    metrics, comparisons, rows = [], [], []
    for r in c["records"]:
        i = r["cell"]
        run = data["runs"][r["run_id"]]
        check = run["first"]
        panels = [s for group in run["panels"].values() for s in group.values()]
        metrics.extend(panels)
        for key in ("assigned", "original"):
            x, log = check[key], check["logged"]
            comparisons.append([
                i, key, f"{log['loss_ce']:.6f}", f"{x['loss_ce']:.6f}", f"{x['loss_error']:.3g}",
                f"{log['grad_norm']:.5f}", f"{x['grad_norm']:.5f}", f"{x['norm_error']:.3g}",
                "yes" if x["matches"] else "no",
            ])
        rows.append([
            i, f"{check['different_targets']}/{check['n']}",
            f"{sum(x['same_rows'] for x in panels):,}/{sum(x['n'] for x in panels):,}",
            sum(x["changed_decisions"] for x in panels), f"{max(x['probability']['max'] for x in panels):.3g}",
            f"{max(abs(x['replayed_auc']-x['saved_auc']) for x in panels):.3g}",
            f"{run['max_mass_error_gev']:.3g}", f"{run['wall_seconds']:.2f}",
        ])
    identity = max(r["first"][k]["identity_error"] for r in data["runs"].values() for k in ("assigned", "original"))
    flagged = sum(len(m["inspect_rows"]) for m in metrics)
    url = f"https://huggingface.co/{data['repo']}/tree/{data['revision']}"
    return [
        "## Which targets drove the first update?",
        replay_summary(c),
        "The [verification plan](control-replay-plan.md) was written after the first assessments. "
        "It compares training logs with an eager recalculation on the first batch, holding "
        "initial weights, jets and order fixed. Assigned uses the permuted target. Original uses "
        "the true target for the same forward pass. CE is mean cross-entropy in nats. Norm "
        "is the Euclidean gradient norm before clipping. Differences are absolute. "
        "A match requires both tolerances from the plan.",
        table(["Cell", "Target", "Logged CE", "Eager CE", "Δ CE", "Logged norm", "Eager norm", "Δ norm", "Match"], comparisons),
        f"The largest difference from the separate FP64 binary loss identity across all microbatches "
        f"and assignments was {identity:.3g} nats. The complete sequence of consumed row IDs and digest of their assigned targets "
        "provide additional checks. Reproducing two summary statistics does not identify a unique "
        "gradient vector or prove the absence of leakage.",
        "## Do the released control weights reproduce the predictions?",
        f"[Pinned tensor states]({url}) · [Verification program](../../scripts/audit_controls.py) · "
        "[Comparisons](../../results/controls/replay.json) · [Changed logits](../../results/controls/replay.npz)",
        f"Hardware was {data['device']} with PyTorch {data['torch']}. The second column counts rows "
        "whose assigned class differed from the original in the first batch. Exact rows match "
        "both logits. Flips count changed hard decisions. The last three differences are maximum "
        "absolute changes across the checked panels and states, with mass checked only on B. "
        f"The fixed decision and probability thresholds flagged {flagged:,} prediction rows for inspection. "
        "Wall times include retrieving the state files and executing the first-batch check on each run.",
        table(["Cell", "Targets changed", "Exact rows", "Flips", "Δ probability", "Δ AUC", "Δ mass (GeV)", "Seconds"], rows),
    ]
