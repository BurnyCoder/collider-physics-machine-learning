"""Tiny ROOT data use the same branch contract as the Particle Transformer reader."""

import io
import tarfile

import awkward as ak
import h5py
import numpy as np
import pytest
import uproot

from collider_ml.data.datasets import map_pdgid_to_qg_exp
from collider_ml.data.jetclass import FIELDS, Layout, convert_archive, validate_cache
from collider_ml.evaluation.metrics import JETCLASS_CLASSES, compute_multiclass_metrics


def make_archive(folder, problem=None):
    """Use deliberately uninformative filenames and unequal multiplicities across classes."""
    path = folder / "val.tar"
    with tarfile.open(path, "w") as archive:
        for i, label in enumerate(JETCLASS_CLASSES):
            if problem == "missing" and i == 3:
                continue
            n = 2 if problem == "short" and i == 3 else 3
            length = i % 2 + 1
            jets = {name: ak.Array([[j + 1.0] * length for j in range(n)]) for name in FIELDS}
            jets.update({f"label_{c}": np.full(n, float(c == label)) for c in JETCLASS_CLASSES})
            jets["jet_nparticles"] = np.full(n, length)
            jets["aux_truth_match"] = np.full(n, 100 + i)
            jets["part_px"] = ak.Array([[100.0 * i + j] * length for j in range(n)])
            if i == 3:
                if problem == "two":
                    jets["label_QCD"][0] = 1
                elif problem == "unused":
                    jets["label_QCD"][-1] = 1
                elif problem == "nan":
                    jets["part_energy"] = jets["part_energy"] * np.nan
                elif problem == "counts":
                    jets["part_py"] = ak.Array([[1.0], [1.0, 1.0, 1.0], [1.0, 1.0]])
            root = folder / f"arbitrary-{99 - i}.root"
            with uproot.recreate(root) as f:
                f.mktree("tree", jets)
            data = root.read_bytes()
            info = tarfile.TarInfo(root.name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path


def test_source_order_and_features(tmp_path):
    """Read labels, take the registered prefix within each file, then interleave by class."""
    src = make_archive(tmp_path)
    dest = tmp_path / "out.h5"
    layout = Layout("val", 1, 3, 2)
    convert_archive(src, dest, layout, "example")
    validate_cache(dest, layout, "example")
    with h5py.File(dest) as f:
        np.testing.assert_array_equal(f["labels"][:], np.tile(np.arange(10), 2))
        np.testing.assert_array_equal(np.diff(f["offsets"]), np.tile([1, 2], 10))
        rows = f["offsets"][:-1]
        np.testing.assert_array_equal(
            f["p4"][rows, 1], np.tile(100 * np.arange(10), 2) + np.repeat([0, 1], 10)
        )
        assert f["extra_scalars"].shape == (30, 10)
        np.testing.assert_allclose(f["extra_scalars"][-1, 6:], [np.tanh(2), 1, np.tanh(2), 1])
        assert "aux_truth_match" not in f
    with pytest.raises(ValueError):
        validate_cache(dest, layout, "other")
    with h5py.File(dest, "r+") as f:
        f["labels"][0] = 2
    with pytest.raises(ValueError):
        validate_cache(dest, layout, "example")


@pytest.mark.parametrize("problem", ["two", "unused", "nan", "counts", "missing", "short"])
def test_malformed_or_partial_input_fails_closed(tmp_path, problem):
    src = make_archive(tmp_path, problem)
    path = tmp_path / "out.h5"
    with pytest.raises(ValueError):
        convert_archive(src, path, Layout("val", 1, 3, 2), "example")
    assert not path.exists()


def test_metric_domains_and_unsupported_particle_codes():
    y = np.arange(10)
    logits = np.eye(10)
    for targets in (y - 1, y + 0.1, y[:-1]):
        with pytest.raises(ValueError):
            compute_multiclass_metrics(targets, logits)
    for t in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            compute_multiclass_metrics(y, logits, temperature=t)
    for pid in (15, 24, 321.5, np.nan):
        with pytest.raises(ValueError):
            map_pdgid_to_qg_exp(np.array([pid]))


def test_independent_comparison_catches_a_plausible_but_wrong_momentum(tmp_path):
    """Matching counts, balance and labels cannot detect a corrupted physical feature."""
    from collider_ml.evaluation.jetclass import verify_conversion

    src = make_archive(tmp_path)
    dest = tmp_path / "out.h5"
    layout = Layout("val", 1, 3, 2)
    convert_archive(src, dest, layout, "example")
    checks = verify_conversion(src, dest, files_per_class=1, rows=3, take=2)
    assert checks["n_jets"] == 20
    assert checks["n_particles"] == 30
    assert checks["class_counts"] == dict.fromkeys(JETCLASS_CLASSES, 2)
    with h5py.File(dest, "r+") as cache:
        cache["p4"][0, 0] += 1
    validate_cache(dest, layout, "example")
    with pytest.raises(ValueError, match="part_energy"):
        verify_conversion(src, dest, files_per_class=1, rows=3, take=2)
