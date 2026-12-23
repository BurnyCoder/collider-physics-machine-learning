"""Compact, verified numbers for the validation-only Top factorial comparison."""

from collider_ml.evaluation.factorial import SEEDS, UPDATES, VISITS, cell_spec, schedule
from collider_ml.evaluation.factorial_records import name, verify
from collider_ml.evaluation.factorial_replay import verified_replay

from .usage import sampled_usage

ARMS = {"11": "Both", "00": "Neither", "10": "Coupling only", "01": "Pair bias only"}
EFFECT = {
    "C": "Coupling", "P": "Pair bias", "CP": "Interaction",
    "C0": "Coupling, no pair bias", "C1": "Coupling with pair bias",
    "P0": "Pair bias, no coupling", "P1": "Pair bias with coupling", "joint": "Both minus neither",
}


def summary(item, panel):
    """Use a short public representation of each fit. Keep full telemetry in the cell file."""
    cfg = item["config"]
    seed, code = cell_spec(item["cell"])
    history = item["history"]
    # The canonical example indices stored by the trainer are local to the filtered panel.
    examples = [
        {"row": int(panel[r["index"]]), "label": r["true_label"], "p": r["probabilities"][1],
         "pred": r["pred_label"], "mass": r["jet_mass"], "pt": r["jet_pt"], "n": r["multiplicity"]}
        for r in item["samples"]
    ]
    return {
        "cell": item["cell"], "file": name(item["cell"]), "id": cfg["run_id"], "seed": seed,
        "arm": code, "block": SEEDS.index(seed)+1, "values": item["values"],
        "initial": item["initial_state"], "final": item["final_state"], "revision": item["code"],
        "recipe": item["recipe_sha256"], "order": item["trace"]["order_sha256"],
        "software": item["software_sha256"], "weights": item["weights_sha256"],
        "n_train": item["trace"]["class_counts"], "norms": item["norms"], "examples": examples,
        "params": item["params"], "trainable": item["trainable"], "gpu": item["gpu"],
        "seconds": item["seconds_to_capture"], "restarts": len(item["interruptions"]),
        "peak": max(r["vram_peak_gb"] for r in history), "reserved": max(r["vram_reserved_gb"] for r in history),
        "ram": max(r["ram_used_gb"] for r in history), "cpu": max(r["cpu_percent"] for r in history),
        "device": sampled_usage(history),
        "log": [{k: r[k] for k in ("step", "lr", "grad_norm", "loss_total", "elapsed_sec")}
                for r in history if "loss_total" in r],
    }


def verified():
    """Join checked inputs, runs and paired estimates without any classifier or probe fit."""
    import numpy as np

    from collider_ml.evaluation.factorial import DIRECTORY

    from .early_comparisons import LABELS

    raw = verify()
    with np.load(DIRECTORY/"inputs.npz", allow_pickle=False) as panel:
        indices = panel["panel"]
    records = [summary(item, indices) for item in raw["cells"]]
    if len({r["software"] for r in records}) > 1:
        raise ValueError("Check differences in training software before pooling blocks")
    return {
        "records": records, "schedule": [list(x) for x in schedule()], "seeds": list(SEEDS),
        "total": len(schedule()), "steps": UPDATES, "visits": VISITS, "panel": raw["panel"],
        "analysis": raw["analysis"], "arms": ARMS, "labels": LABELS, "effects": EFFECT,
        "sensitivity": raw["sensitivity"],
        "replay": verified_replay(raw["cells"]),
    }


def replay_summary(d):
    """Count predictions across fits without inflating the number of validation jets."""
    if not d.get("replay"):
        return ""
    rows = list(d["replay"]["runs"].values())
    return (
        f"Replaying {len(rows)} released Top fits reproduced both logits exactly for "
        f"{sum(x['same_rows'] for x in rows):,} of {sum(x['n'] for x in rows):,} "
        f"predictions on the same {rows[0]['n']:,} validation jets. "
        f"{sum(x['changed_decisions'] for x in rows):,} decisions changed."
    )


def resource_summary(d):
    """Sum wall time before capture. Host RAM and device peaks do not add across runs."""
    rows = d["records"]
    if not rows:
        return None
    seconds = sum(r["seconds"] for r in rows)
    return {
        "seconds": seconds, "remaining_seconds": seconds*(d["total"]-len(rows))/len(rows),
        "peak": max(r["peak"] for r in rows), "ram": max(r["ram"] for r in rows),
    }


def signed(v):
    """Use a typographic minus on signed differences, never a dash for missing evidence."""
    return format(v, "+.6f").replace("-", "−")


def findings(d):
    """Do not issue a sign decision before every planned seed and every arm is present."""
    from .early_sensitivity import direction_limit

    a = d["analysis"]
    count = len(d["records"])
    head = (
        f"**Early Top training.** {count}/{d['total']} fits at {d['steps']:,} updates, "
        f"{a['complete_blocks']} complete seed blocks. The design varies two components during training. "
        "The endpoint is validation loss in nats per jet. Lower is better."
    )
    if not a["tests"]:
        return head + " Formal tests are withheld until the full matrix is available."
    messages = [head]
    for key in ("C", "P", "CP"):
        test = a["tests"][key]
        direction = test["direction"]
        if key == "CP":
            result = "interaction direction unresolved" if direction is None else direction + " interaction"
        else:
            result = {
                "negative": "loss decreased", "positive": "loss increased", None: "direction unresolved",
            }[direction]
            if test["contradicts"]:
                result += ", and the mean contradicts the predicted reduction"
        name = "Interaction" if key == "CP" else "Our " + EFFECT[key].lower()
        messages.append(
            f"{name} ({signed(a['contrasts'][key]['mean'])} mean, {test['negative']}/{test['nonzero']} "
            f"negative among non-ties, Holm p = {test['p_holm']:.4g}) — {result}."
        )
    if limit := direction_limit(d):
        messages.append(limit)
    messages.append(
        "The sign tests address consistency across seeds on fixed data. These short fits cannot "
        "establish a gain after full training or settle the original hypotheses."
    )
    return " ".join(messages)
