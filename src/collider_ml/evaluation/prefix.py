"""Verify the independently archived prefix from before the first QG validation."""

from hashlib import sha256
from math import isfinite


def check_recovery(old, replayed, *, first_state=None):
    """Require the original source, complete logged prefix and every measured training value.

    Elapsed time and machine usage are observations of different executions.
    See reports/reviews/qg-precheckpoint.md for the decision made before replay.
    """
    fields = ("step", "epoch", "lr", "loss_total", "loss_ce", "grad_norm",
              "sigma_v_median", "sigma_s_median", "irrep_spectral_ratio")
    if any(replayed.get(k) != v for k, v in old["source"].items()):
        raise ValueError("The original training configuration or input identity changed")
    if first_state is not None and sha256(first_state).hexdigest() != old["epoch1_sha256"]:
        raise ValueError("The recorded sampler state changed")
    rows = old["interrupted_history"]
    train = old["source"]["config"]["training"]
    if not rows or len(replayed["history"]) < len(rows):
        raise ValueError("Incomplete recorded prefix")
    last = rows[-1]["step"]
    if (
        not isinstance(last, int) or not 1 <= last < train["val_interval_steps"]
        or [r["step"] for r in rows] != sorted({1, *range(train["log_interval_steps"], last+1, train["log_interval_steps"])})
        or not isfinite(rows[-1]["elapsed_sec"]) or rows[-1]["elapsed_sec"] <= 0
    ):
        raise ValueError("Invalid chronology before the first validation")
    for before, after in zip(rows, replayed["history"][:len(rows)], strict=True):
        if (
            any(k.startswith("val_") for r in (before, after) for k in r)
            or any(not isfinite(before[k]) or before[k] != after[k] for k in fields)
        ):
            raise ValueError("Unexpected validation event or changed training diagnostic")
    return {"last": last, "rows": len(rows), "fields": len(fields),
            "interrupted_seconds": rows[-1]["elapsed_sec"]}
