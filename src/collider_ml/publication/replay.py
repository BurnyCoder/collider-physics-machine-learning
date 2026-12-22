"""Verify the repeated predictions and render an evidence trail from sparse differences."""

import json

import numpy as np

from .data import RESULTS, ROOT, read, write
from .tables import table

FOLDER = RESULTS / "replay"
MODES = {
    "joint_spurions": "Joint FP32",
    "fixed_lab_spurions": "Fixed lab FP32",
    "joint_double": "Joint FP64",
}


def verified_replays(runs):
    """Require the declared model, exact rows, complete readouts and raw boost arrays."""
    from collider_ml.evaluation.evidence import digest
    from collider_ml.evaluation.reproduction import drift, restore

    verified = {}
    manifest = read("frozen/manifest")
    for key, r in runs.items():
        path = FOLDER / f"{key}.json"
        if not path.is_file():
            continue
        record = json.loads(path.read_bytes())
        arrays = FOLDER / f"{key}.npz"
        source = runs["M2v2"] if key == "C1b" else r
        if (
            record["run_id"] != r["id"]
            or record["release"] != source["weights"]
            or record["original_file_sha256"] != manifest[r["id"]]["sha256"]
            or record["arrays_sha256"] != digest(arrays)
            or (
                key != "C1b"
                and record["test"]["panel_sha256"] != manifest[r["id"]]["test_panel_sha256"]
            )
        ):
            raise ValueError(f"Unmatched reproduction for {key}")
        with (
            np.load(arrays, allow_pickle=False) as delta,
            np.load(RESULTS / f"frozen/{r['id']}.npz", allow_pickle=False) as frozen,
        ):
            for split in ("val", "test"):
                restore(
                    frozen[f"{split}_logits"],
                    delta[f"{split}_rows"],
                    delta[f"{split}_logits"],
                    record[split],
                )
            if r["weights"] and record["cpu_example"]["target"] != frozen["val_targets"][0]:
                raise ValueError("Wrong validation example")
            expected = set(MODES) if r["boost"].get("joint_spurions") else set()
            if set(record["boosts"]) != expected:
                raise ValueError("Missing or unexpected transformation")
            for mode in expected:
                replay = record["boosts"][mode]
                stack = delta[mode]
                calculated = drift(stack)
                if stack.shape != (5, 1024, 2) or calculated["any_flips"] != replay["any_flips"]:
                    raise ValueError("Unverified transformation panel")
                for gamma, actual in calculated["gammas"].items():
                    saved = replay["gammas"][gamma]
                    for stat, value in actual.items():
                        if stat == "flip_rows":
                            match = value == saved[stat]
                        else:
                            match = np.isclose(value, saved[stat], rtol=1e-10, atol=1e-14)
                        if not match:
                            raise ValueError(f"Unmatched {key} {mode} {gamma} {stat}")
        for kind in ("probes", "scalar_probes"):
            values = record["probes"].get(kind, {})
            if set(values) != set(r[kind]):
                raise ValueError(f"Wrong readouts for {key}")
            for target, v in values.items():
                old = r[kind][target]
                if (
                    not np.isclose(v["delta_r2"], v["r2"] - old["r2"], atol=1e-13)
                    or v["same_alpha"] != np.isclose(v["best_alpha"], old["best_alpha"])
                    or any(v[n] != old[n] for n in ("n_val", "n_test"))
                ):
                    raise ValueError(f"Inconsistent probe summary for {key} {target}")
        verified[key] = record
    return verified


def aggregate(records):
    """Summarize discrepancies without dropping repeated input rows or controls."""
    panels = [r[split] for r in records.values() for split in ("val", "test")]
    fits = [v for r in records.values() for group in r["probes"].values() for v in group.values()]
    return {
        "n": sum(p["n"] for p in panels),
        "exact": sum(p["same_rows"] for p in panels),
        "changed": sum(p["changed_decisions"] for p in panels),
        "max_prob": max(p["probability"]["max"] for p in panels),
        "investigate": sum(len(p["inspect_rows"]) for p in panels),
        "readouts": len(fits),
        "max_probe": max((abs(v["delta_r2"]) for v in fits), default=0),
        "changed_alpha": sum(not v["same_alpha"] for v in fits),
    }


def coverage(d):
    """All counts are outputs per run and split. Several models see the same inputs."""
    records = d["replay"]
    a = aggregate(records)
    return (
        f"Replayed **{len(records)} of {len(d['runs'])}** archived evaluations from pinned "
        f"parameters. Of {a['n']:,} validation and test predictions, {a['exact']:,} matched "
        f"both logits exactly and {a['changed']:,} changed the predicted class. Maximum "
        f"absolute change in class-one probability {a['max_prob']:.6g}. These counts include "
        "the same jets across runs."
    )


def boosts(records):
    """Include every condition and distinguish a per-boost count from a union of jets."""
    rows = []
    for key, rec in records.items():
        for mode, v in rec["boosts"].items():
            cells = list(v["gammas"].values())
            rows.append(
                [
                    key,
                    MODES[mode],
                    v["n"],
                    *(q["decision_flips"] for q in cells),
                    v["any_flips"],
                    f"{max(q['rel_logit_err_max'] for q in cells):.4g}",
                    f"{max(q['abs_prob_err_max'] for q in cells):.4g}",
                    max(v["invalid_rest_frames"]),
                ]
            )
    return table(
        [
            "Model",
            "Condition",
            "Jets",
            "γ=1",
            "1.5",
            "2",
            "3",
            "5",
            "Any flip",
            "Max relative logit error",
            "Max abs. ΔP",
            "Max invalid frames",
        ],
        rows,
    )


def details(d):
    """Build a reproducible per-model and per-probe comparison report."""
    records = d["replay"]
    stats = aggregate(records)
    rows, fits, cpu, timing = [], [], [], []
    for key, rec in records.items():
        for split in ("val", "test"):
            s = rec[split]
            rows.append(
                [
                    f"[{key}](../../results/replay/{key}.json)",
                    split,
                    f"{s['n']:,}",
                    f"{s['same_rows']:,}",
                    *(f"{s['logits'][what]:.4g}" for what in ("mean", "p99", "max")),
                    *(f"{s['probability'][what]:.4g}" for what in ("mean", "p99", "max")),
                    s["changed_decisions"],
                    len(s["inspect_rows"]),
                ]
            )
        for kind, group in rec["probes"].items():
            for target, v in group.items():
                orig = d["runs"][key][kind][target]
                fits.append(
                    [
                        key,
                        "pooled" if kind == "probes" else "scalar",
                        target,
                        v["n_val"],
                        v["n_test"],
                        f"{orig['best_alpha']:.5g}",
                        f"{v['best_alpha']:.5g}",
                        f"{orig['r2']:.6f}",
                        f"{v['r2']:.6f}",
                        f"{v['delta_r2']:+.5g}",
                    ]
                )
        if row := rec.get("cpu_example"):
            cpu.append(
                [
                    key,
                    row["target"],
                    f"{row['probabilities'][1]:.6f}",
                    f"{row['max_probability_error']:.4g}",
                ]
            )
        hw = rec["hardware"]
        timing.append(
            [
                key,
                f"{rec['elapsed_sec']:.1f}",
                rec["batch_size"],
                rec["graph_enabled"],
                hw["vram_peak_gb"],
                hw["vram_reserved_gb"],
                hw["cpu_percent"],
                hw["ram_used_gb"],
            ]
        )
    return "\n\n".join(
        [
            "# Reproduction from released weights",
            "[Fixed protocol](validation-control-protocol.md) · [Code](../../scripts/audit_release.py) · "
            "[Source archives](../../results/frozen/README.md) · [All differences and boost arrays](../../results/replay/) · "
            "[Reproduction commands](../../docs/reproducibility.md#verify-the-weights-against-the-frozen-outputs)",
            coverage(d),
            "## Logit and probability differences",
            "Each row compares a complete split. The model received no labels or row numbers. We restored the original row order before comparing. Errors are absolute. The logits column summarizes both components. P is the raw probability of class one. A sign change or probability error above 0.0001 triggers inspection, even if the average is small.",
            table(
                [
                    "Key",
                    "Split",
                    "Rows",
                    "Exact pairs",
                    "Mean logits",
                    "p99 logits",
                    "Max logits",
                    "Mean P",
                    "p99 P",
                    "Max P",
                    "Class changes",
                    "Flagged",
                ],
                rows,
            ),
            f"Flagged {stats['investigate']:,} outputs. Review the corresponding `inspect_rows` and saved replacements. "
            "Exact matching can verify a release against a recovered output. It cannot rule out undocumented runs, shared events or adaptive test use.",
            "## Boosted inputs",
            "Each γ column counts decisions that differ from the unboosted prediction on the same jet. Any flip counts distinct jets across those columns. Errors are maxima over the entire sweep. Relative logit errors can be large near a zero denominator. Invalid frames count jets with nonpositive or effectively null total four-momentum at the worst setting. Fixed references change the relation to the laboratory. Only the joint rows probe intended numerical invariance. These are deterministic prefixes, with no augmentation of the number of independent jets.",
            boosts(records),
            cancellations(records),
            "## Linear readouts",
            f"Recomputed {stats['readouts']} readouts using the same validation prefix and linear model. "
            f"The largest absolute difference in test R² was {stats['max_probe']:.5g}. "
            f"{stats['changed_alpha']} ridge penalties differed. The [method limits](../standardized-methods-review.md) "
            "apply even when replay agrees. The predictions can depend on rounding in feature extraction and linear algebra.",
            table(
                [
                    "Key",
                    "Readout",
                    "Target",
                    "Validation n",
                    "Test n",
                    "Old α",
                    "New α",
                    "Old R²",
                    "New R²",
                    "ΔR²",
                ],
                fits,
            ),
            "## Card examples on CPU",
            "The first local validation jet is compared with the archived batched GPU calculation. Class one denotes top or quark. C1b has no separate weights.",
            table(["Model", "Label", "CPU P(1)", "Max abs. ΔP"], cpu),
            "## Resource observations",
            "The wall time includes data preparation, CPU inference for card examples, verification, readouts and sweeps where applicable. System memory and CPU and GPU reservation are final snapshots. Peak allocation is the PyTorch high-water mark reset for the replay. CUDA graph eligibility allows eager execution for readouts and partial batches. No cloud instance was used.",
            table(
                [
                    "Key",
                    "Seconds",
                    "Batch",
                    "Graphs",
                    "Peak allocated GiB",
                    "Reserved GiB",
                    "System CPU %",
                    "System RAM GiB",
                ],
                timing,
            ),
        ]
    )


def render(d):
    """Leave no hand-copied numerical rows in the report."""
    if d["replay"]:
        write(ROOT / "reports/reviews/released-weights.md", details(d))


def findings(d, prefix):
    """Distinguish decision counts on rerun from missing counts in the first release."""
    parts = [coverage(d)]
    for key in ("M2v3", "M4a"):
        sweep = d["replay"].get(key, {}).get("boosts", {})
        if sweep:
            joint, lab = sweep["joint_spurions"], sweep["fixed_lab_spurions"]
            parts.append(
                f"On {key}, {joint['any_flips']:,}/{joint['n']:,} jets changed decisions under at least one "
                f"joint FP32 boost, versus {lab['any_flips']:,}/{lab['n']:,} with fixed lab references."
            )
    sweeps = {k: v["boosts"] for k, v in d["replay"].items() if v["boosts"]}
    if sweeps:
        parts.append(numerics(sweeps))
    parts += [
        "Numerical agreement on a fixed prefix cannot establish exact symmetry.",
        f"[Release check]({prefix}released-weights.md) · [Follow-up protocol]({prefix}validation-control-protocol.md)",
    ]
    return " ".join(parts)


def numerics(sweeps):
    """Report decision stability and continuous drift on different scales."""

    def peak(key, name):
        return max(v["abs_prob_err_max"] for v in sweeps[key][name]["gammas"].values())

    who = max(sweeps, key=lambda k: peak(k, "joint_spurions"))
    changed = [
        f"{k} changed class on {v['joint_spurions']['any_flips']} distinct jets under joint FP32 boosts. "
        for k, v in sweeps.items()
        if v["joint_spurions"]["any_flips"]
    ]
    return "".join(changed) + (
        f"The largest absolute probability change under a joint FP32 boost was "
        f"{peak(who, 'joint_spurions'):.4g} ({who}). For the same model the FP64 maximum "
        f"was {peak(who, 'joint_double'):.4g}. Stable accuracy can hide both probability drift and offsetting class changes."
    )


def cancellations(records):
    """Directly count changes toward and away from the correct class on the same jet."""
    rows = []
    for key, record in records.items():
        if not record["boosts"]:
            continue
        meta = record["boosts"]["joint_spurions"]
        with np.load(FOLDER / f"{key}.npz") as data:
            scores = data["joint_spurions"]
        with np.load(RESULTS / f"frozen/{record['run_id']}.npz") as archive:
            y = archive["test_targets"][: len(scores[0])]
        called = scores[:, :, 1] >= scores[:, :, 0]
        for gamma, value in zip(meta["gammas"], called, strict=True):
            ids = np.flatnonzero(value != called[0])
            if not len(ids):
                continue
            won = value[ids] == y[ids]
            rows.append(
                [
                    key,
                    gamma.split("_")[1],
                    ", ".join(map(str, ids[won])) or "—",
                    ", ".join(map(str, ids[~won])) or "—",
                    f"{(value == y).mean():.6f}",
                    f"{(called[0] == y).mean():.6f}",
                ]
            )
    if not rows:
        return "There were no joint FP32 decision changes in the completed sweeps."
    return (
        "**Joint FP32 decision changes.** Original zero-based test indices below. Opposing changes can cancel in accuracy. "
        "The historical hard-floor and smooth-floor runs also differ in regularization, optimizer schedule and training history. "
        "This comparison cannot isolate smoothing.\n\n"
        + table(
            [
                "Model",
                "γ",
                "Became correct",
                "Became incorrect",
                "Boosted accuracy",
                "Identity accuracy",
            ],
            rows,
        )
    )


def appendix(d):
    """Summarize the independent precision sweep in the manuscript."""
    if not d["replay"]:
        return "% No released model replay is available yet."
    records = d["replay"]
    a = aggregate(records)
    lines = [
        r"\paragraph{Replay from pinned weights.}",
        f"Replaying {len(records)} archived evaluations produced {a['n']:,} validation and test "
        f"predictions, counting repeated uses of an input. Both logits matched exactly on "
        f"{a['exact']:,} rows. There were {a['changed']:,} class changes. "
        f"The largest absolute difference in raw probability was {a['max_prob']:.4g}. "
        f"Across {a['readouts']} readouts the largest absolute difference in test $R^2$ "
        f"was {a['max_probe']:.4g}. "
        r"The \repo{reports/reviews/released-weights.md}{complete replay report} includes the "
        r"per-model diagnostics and \repo{results/replay/}{raw transformation arrays}.",
    ]
    transforms = {k: v["boosts"] for k, v in records.items() if v["boosts"]}
    if transforms:
        lines += [
            r"\begin{center}\small",
            r"\begin{tabular}{lrrrrr}\toprule",
            r" & \multicolumn{3}{c}{Distinct jets with a flip} & \multicolumn{2}{c}{Max joint relative error}\\",
            r"Model & Joint FP32 & Fixed FP32 & Joint FP64 & FP32 & FP64\\\midrule",
        ]
        for key, modes in transforms.items():
            n = modes["joint_spurions"]["n"]
            flips = [str(modes[m]["any_flips"]) for m in MODES]
            errors = [
                max(v["rel_logit_err_max"] for v in modes[m]["gammas"].values())
                for m in ("joint_spurions", "joint_double")
            ]
            lines.append(" & ".join([key, *flips, *(f"{v:.3g}" for v in errors)]) + r" \\")
        lines += [
            r"\bottomrule\end{tabular}\end{center}",
            f"Each sweep uses the same {n:,} jets within its task. A flip changes the "
            "binary choice at any sampled boost relative to the identity. Fixed references "
            "change the physical input. The FP64 replay promotes the stored tensors and "
            "uses joint transformations. No finite sweep can prove exact equivariance.",
            numerics(transforms),
        ]
    return "\n".join(lines)
