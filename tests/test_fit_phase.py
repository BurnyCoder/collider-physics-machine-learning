"""A pre-assessment fit must work with only training and validation inputs."""

import logging

import h5py
import numpy as np
import pytest

from collider_ml import pipeline


def test_qg_fit_never_opens_or_downloads_the_test_split(tmp_path, monkeypatch):
    """Missing assessment files should be irrelevant before freezing the winner."""
    cfg = pipeline.load_yaml_config("configs/t1_b5a_qg_exp.yaml")
    cfg["training"].update(eval_batch_size=4, max_val_batches=2)
    cfg["data"].update(prefetch_batches=0)
    root = tmp_path / "qg_exp" / "csr"
    root.mkdir(parents=True)
    for name in ("train", "val"):
        # The shortest events are last. Taking the prefix after sorting changes the panel.
        n = np.arange(16, 0, -1)
        with h5py.File(root / (name + ".csr.h5"), "w") as data:
            data["labels"] = np.arange(len(n)) % 2
            data["offsets"] = np.r_[0, n.cumsum()]
            data["p4"] = np.ones((n.sum(), 4), dtype=np.float32)
            data["extra_scalars"] = np.ones((n.sum(), 6), dtype=np.float32)

    def unexpected(*args):
        pytest.fail("No download or preprocessing during isolated fitting")

    monkeypatch.setattr(pipeline, "prepare_qg_exp_dataset", unexpected)
    bundle = pipeline.prepare_data_phase(cfg, {"DATA_DIR": str(tmp_path)}, logging.getLogger(), fit_only=True)
    assert all(bundle[name] is None for name in ("test_ds", "test_loader", "boost_loader"))
    assert bundle["in_s_channels"] == 10
    assert len(bundle["train_ds"]) == len(bundle["val_ds"]) == 16
    assert sorted(i for batch in bundle["val_train_loader"].batch_sampler for i in batch) == list(range(8))
    # Missing training input must be an error, never a new random split or a test fallback.
    (root / "train.csr.h5").unlink()
    with pytest.raises(FileNotFoundError):
        pipeline.prepare_data_phase(cfg, {"DATA_DIR": str(tmp_path)}, logging.getLogger(), fit_only=True)
