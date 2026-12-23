"""The two QG domains must use the same class orientation and particle features."""

import h5py
import numpy as np
import pytest


def test_identical_conversion_for_the_two_sources(tmp_path):
    from collider_ml.data.download import convert_qg_files

    first = np.array([[[5, 0, np.pi/2, -11], [4, .4, 0, -211], [0, 0, 0, 0]],
                      [[3, -.8, np.pi, 130], [0, 0, 0, 0], [0, 0, 0, 0]]])
    np.savez(tmp_path/"a.npz", X=first, y=np.array([1., 0.]))
    np.savez(tmp_path/"b.npz", X=first[::-1], y=np.array([0., 1.]))
    files = [tmp_path/"a.npz", tmp_path/"b.npz"]
    target = tmp_path/"out.h5"
    convert_qg_files(files, target, "fixture")
    with h5py.File(target) as f:
        assert f.attrs["dataset"] == "fixture"
        np.testing.assert_array_equal(f["labels"][:], [1, 0, 0, 1])
        np.testing.assert_array_equal(f["offsets"][:], [0, 2, 3, 4, 6])
        np.testing.assert_allclose(f["p4"][0], [5, 0, 5, 0], atol=1e-12)
        np.testing.assert_allclose(f["p4"][1], [4*np.cosh(.4), 4, 0, 4*np.sinh(.4)], rtol=1e-6)
        np.testing.assert_array_equal(f["extra_scalars"][:3], [
            [0, 0, 0, 1, 0, 1], [0, 1, 0, 0, 0, -1], [0, 0, 1, 0, 0, 0],
        ])
    with pytest.raises(FileExistsError):
        convert_qg_files(files, target, "other")
    for pos, value in [((0, 1, 3), 0), ((0, 0, 3), 11.2), ((1, 0, 0), 0),
                       ((0, 1, 1), np.nan), ((0, 2, 2), 1.), ((1, 0, 0), -1)]:
        x = first.copy()
        x[pos] = value
        np.savez(tmp_path/"bad.npz", X=x, y=np.array([0., 1.]))
        with pytest.raises(ValueError):
            convert_qg_files([tmp_path/"bad.npz"], tmp_path/"bad.h5", "bad")
        assert not (tmp_path/"bad.h5").exists()
    for y in (np.array([.1, 1.]), np.array([1.]), np.array([[0, 1]])):
        np.savez(tmp_path/"bad.npz", X=first, y=y)
        with pytest.raises(ValueError):
            convert_qg_files([tmp_path/"bad.npz"], tmp_path/"bad.h5", "bad")


def test_a_collision_in_any_input_definition_excludes_that_row():
    from collider_ml.evaluation.generator_inputs import exclusion_union

    # 3 training rows, 2 validation, 2 test, 6 in the independent simulation.
    clean = [np.arange(a, b) for a, b in ((0, 3), (3, 5), (5, 7), (7, 13))]
    defs = {name: [*clean[:3], clean[-1].copy()] for name in
            ["exact", "rounded", "capped_exact", "capped_rounded"]}
    defs["exact"][-1][0] = 2
    defs["capped_exact"][-1][1] = 3
    defs["rounded"][-1][2] = 6
    defs["capped_rounded"][-1][4] = 10
    keep, report = exclusion_union(defs)
    np.testing.assert_array_equal(keep, [0, 0, 0, 1, 0, 1])
    assert report["exact"]["train_herwig"] == 1
    assert report["capped_rounded"]["herwig_repeats"] == 1
    with pytest.raises(ValueError):
        exclusion_union({"exact": clean})
    with pytest.raises(ValueError):
        exclusion_union({**defs, "exact": [np.array([0, 0, 1]), *clean[1:]]})
