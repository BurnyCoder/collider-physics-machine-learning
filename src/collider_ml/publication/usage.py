"""Report short-window device readings separately from PyTorch memory counters."""

from statistics import median


def sampled_usage(history):
    """Training snapshots only, without interpolating gaps or inferring energy use."""
    updates = [row for row in history if "loss_total" in row]
    seen = [r for r in updates if "gpu_percent" in r and "device_used_gib" in r]
    if not seen:
        return None
    if any(not (0 <= r["gpu_percent"] <= 100 and 0 < r["device_used_gib"] < float("inf")) for r in seen):
        raise ValueError("Invalid GPU telemetry")
    return {
        "count": len(seen), "total": len(updates), "median": median(r["gpu_percent"] for r in seen),
        "max_used": max(r["device_used_gib"] for r in seen),
    }


def device_text(summary):
    """Report sample coverage and avoid describing snapshots as a time average."""
    if not summary:
        return "Device-wide activity unavailable."
    return (
        f"Whole GPU at {summary['count']}/{summary['total']} training logs had median activity "
        f"{summary['median']:g}% and maximum sampled memory use {summary['max_used']:.2f} GiB."
    )
