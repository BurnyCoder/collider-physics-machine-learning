"""Verify units, missing readings and the distinction between process and board memory."""

import pytest
import torch

from collider_ml import utils
from collider_ml.publication.usage import sampled_usage


def test_optional_device_counters(monkeypatch):
    """Report the queried device's short-window utilization even when it is zero."""
    monkeypatch.setattr(torch.cuda, "utilization", lambda device: 0 if device == 1 else 91)
    monkeypatch.setattr(torch.cuda, "device_memory_used", lambda device: (device+2)*2**30)
    assert utils.device_usage(1) == {"gpu_percent": 0, "device_used_gib": 3.}
    assert utils.device_usage(0) == {"gpu_percent": 91, "device_used_gib": 2.}
    monkeypatch.setattr(torch.cuda, "utilization", lambda device: 101)
    assert not utils.device_usage(0)

    def unsupported(device):
        raise RuntimeError("no NVML")

    monkeypatch.setattr(torch.cuda, "utilization", unsupported)
    assert not utils.device_usage(0)
    assert "gpu_percent" not in utils.get_hardware_telemetry("cpu")


def test_summary_counts_only_training_samples_without_imputing_old_logs():
    """Do not mix idle validation snapshots into a summary of training updates."""
    rows = [{"loss_total": 1., "gpu_percent": u, "device_used_gib": m} for u, m in [(0, 3), (90, 4)]]
    rows.extend([{"loss_total": .3}, {"val_loss": .25, "gpu_percent": 20, "device_used_gib": 5}])
    assert sampled_usage(rows) == {"count": 2, "total": 3, "median": 45, "max_used": 4}
    assert sampled_usage(rows[-2:]) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_available_driver_counters_are_physical():
    """Other platforms can lack NVML even if the CUDA runtime is available."""
    reading = utils.get_hardware_telemetry("cuda")
    if "gpu_percent" in reading:
        assert 0 <= reading["gpu_percent"] <= 100
        assert 0 < reading["device_used_gib"] <= reading["vram_total_gb"]
