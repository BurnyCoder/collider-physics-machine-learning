"""Report validation-only discrepancies, including exact failures against each original output."""

from .attribution import SLIM, label
from .data import ROOT, write
from .tables import table

NAMES = {"m4a": label("M4a"), "slim": SLIM}
PATH = {"slot": "Row slot", "extend": "Extend", "move": "Move references", "shrink": "Trim", "complete": "Total"}


def interpretation(data):
    """Report exact archive matches before interpreting the effect of changing one input."""
    models = data["models"]
    if not models:
        return "Both controlled validation passes are pending."
    checks = [r for m in models.values() for r in m["archive"].values()]
    pending = " The baseline intervention is pending." if "slim" not in models else ""
    if any(c["changed"] for c in checks):
        return "A logit mismatch remains at fixed layout. Layout alone cannot account for all archived differences." + pending
    text = ("Replacing all neighbors by the target jet reproduced both archived logits in each available "
            "comparison at the original slot, length and reference position.")
    if pending:
        return text + pending
    if all(m["fp64"]["complete"]["maximum"] < m["fp32"]["complete"]["maximum"] for m in models.values()):
        text += (" The maximum probability change was smaller in double precision for both models. "
                 "The pattern supports sensitivity to finite precision on these cases.")
    return text


def compact(data):
    """Only show maxima side by side after both models have finished."""
    paragraphs = [interpretation(data)]
    if len(data["models"]) == 2:
        rows = []
        for precision in ("fp32", "fp64"):
            cols = [data["models"][k][precision]["complete"] for k in NAMES]
            rows.append([precision.upper(), *(f"{v['maximum']:.6g}" for v in cols),
                         *(f"{v['flips']:,}/{v['n']:,}" for v in cols)])
        paragraphs.append(table(["Format", NAMES["m4a"], SLIM, "Our flips", "Baseline flips"], rows))
    return "\n\n".join(paragraphs)


def manuscript(data):
    """Append a short, source-linked caveat after the generator comparison."""
    s = data["full"]
    line = (r"\paragraph{Sensitivity to validation layout.} "
            rf"Across {s['n']:,} validation jets, changing the baseline evaluation batches changed "
            rf"at least one logit on {s['changed']:,} jets and {s['flips']:,} decisions. "
            rf"The largest absolute probability change was {s['maximum']:.6g}. ")
    if len(data["models"]) == 2:
        line += rf"On {data['n']:,} selected jets, maximum changes for M4a versus slim were "
        line += " and ".join(
            f"{data['models']['m4a'][p]['complete']['maximum']:.5g} versus "
            f"{data['models']['slim'][p]['complete']['maximum']:.5g} ({p.upper()})"
            for p in ("fp32", "fp64")
        ) + ". "
    return line + interpretation(data) + r" \repo{reports/reviews/validation-layout.md}{Selection and controls}."


def render(data):
    """Keep difficult-case selection separate from the complete validation comparison."""
    q = data["full"]
    rows = []
    for kind, r in [*data["groups"].items(), ("All", q)]:
        rows.append([kind, f"{r['n']:,}", f"{r['changed']:,}", f"{r['flips']:,}",
                     f"{r['mean']:.6g}", f"{r['maximum']:.6g}", f"{r.get('selected', data['n']):,}"])
    body = [
        "# Numerical sensitivity to validation batches",
        "This [post hoc diagnostic](validation-layout-plan.md) uses existing Pythia validation inputs. "
        "It leaves the [model selection and test comparisons](qg-comparison.md) unchanged. "
        "No threshold, weight or temperature is fitted here.",
        "## What changed when we reran validation?",
        f"At update {data['best_step']:,} the same {SLIM} weights scored the same {q['n']:,} jets twice. "
        "Selection sorted only the prefix by particle count. Assessment sorted the full validation set "
        "and then extracted that prefix in original order. Both used the same batch size. A change of "
        "batch can move the beam and time vectors, change the padded length or change the slot within "
        "the batch. A changed jet differs in at least one of the two logits. A flip changes the binary "
        "prediction. Probability differences are absolute, for the quark class before scaling.",
        table(["Changed layout", "Jets", "Changed", "Flips", "Mean ∣Δp∣",
               "Max ∣Δp∣", "Selected"], rows),
        "Fixed means the reference positions and effective length are unchanged. The slot can change "
        "in any group. The two length-only groups distinguish full-pass lengths below or above the "
        "minimum [CUDA graph length](../../src/collider_ml/training/cuda_graphs.py), including equality "
        "in the second group. [Batches collecting features](../../src/collider_ml/training/trainer.py) "
        "run directly and can use a shorter tensor. This grouping describes an association.",
        "[Selection logits](../../results/qg_followup/trajectory.npz) · "
        "[Full validation logits](../../results/qg_followup/predictions.npz) · "
        "[Validation lengths, layouts and chosen indices](../../results/qg_followup/layout.npz) · "
        "[Checked summaries](../../results/qg_followup/layout.json)",
        "## Does the effect survive when every neighbor is replaced?",
        f"We selected {data['n']:,} shared jets, half with the largest absolute changes within each group "
        "and half sampled from the rest. We repeated each jet in every slot. For each model we directly "
        "evaluated the same tensors in single and double precision. The numbers below are maxima of "
        "absolute changes in quark probability for the complete layout change. A smaller value means "
        "less sensitivity. This selection favors difficult cases and cannot estimate a population rate.",
        compact(data),
    ]
    comparisons, effects = [], []
    for name, result in data["models"].items():
        body.append(f"{NAMES[name]} · [Raw repeated batches](../../results/qg_followup/layout_{name}.npz) · "
                    f"[Model, settings and results](../../results/qg_followup/layout_{name}.json)")
        for source, r in result["archive"].items():
            comparisons.append([NAMES[name], source, r["n"], r["changed"], r["flips"], f"{r['maximum']:.6g}"])
        for precision in ("fp32", "fp64"):
            record = result[precision]
            values = []
            for key in PATH:
                e = record[key]
                values.append(f"{e['maximum']:.5g} ({e['flips']})")
            effects.append([NAMES[name], precision.upper(), f"{record['slot_range']:.5g}", *values])
    if comparisons:
        body += [
            "The original slot of each available FP32 archive supplies the reference. "
            "Only the new baseline has recorded logits during selection.",
            table(["Model", "Archive", "Jets", "Changed", "Flips", "Max ∣Δp∣"], comparisons),
            "Each path cell shows maximum absolute change with flips in parentheses. First switch the "
            "slot from its prefix to full-pass position. Extend with masked zeros to the larger length. "
            "Move the three references while holding length fixed. Trim masked zeros to the final length. "
            "Total compares the endpoints. Maxima need not occur on the same jet or add. Slot range "
            "is the largest within-tensor spread over all positions and layouts.",
            table(["Model", "Format", "Slot range", *PATH.values()], effects),
        ]
    body += [
        "## Limits and reproduction",
        "Double precision starts from the same rounded inputs and weights. Batch arithmetic and "
        "reduction order can affect [PyTorch numerical accuracy](https://github.com/pytorch/pytorch/blob/v2.11.0/docs/source/notes/numerical_accuracy.rst). "
        "This experiment cannot identify a particular kernel or establish the absence of leakage. "
        "FP32 means single precision. FP64 means double precision.",
        "Run `uv run --frozen python scripts/audit_validation_layout.py` for the archive check. "
        "[Procedure](../../docs/reproducibility.md#validation-layout) · "
        "[Interventions](../../src/collider_ml/evaluation/layout.py) · "
        "[Verification](../../src/collider_ml/evaluation/layout_records.py)",
    ]
    write(ROOT / "reports/reviews/validation-layout.md", "\n\n".join(body))
