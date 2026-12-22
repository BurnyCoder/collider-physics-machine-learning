"""The rest-frame domain and the individual particle mass shell are separate checks."""

import numpy as np
import pytest

from collider_ml.evaluation.input_domain import inspect_chunk, pair_errors


def test_spacelike_particle_does_not_imply_spacelike_jet():
    momenta = np.array([[1, 2, 0, 0], [3, -2, 0, 0], [1, 1, 0, 0]], dtype="f4")
    stats, masses, _ = inspect_chunk(momenta, np.array([0, 2, 3]))
    assert stats["spacelike_constituents"] == stats["jets_with_spacelike"] == 1
    assert stats["large_relative_deficits"] == 1
    assert stats["min_particle_m2"] == -3
    assert stats["nonphysical_totals"] == stats["fallback"] == 1
    assert stats["speed_cap"] == stats["fallback_with_pairs"] == 0
    assert stats["single_constituent"] == 1
    np.testing.assert_array_equal(masses, [4, 0])


def test_transverse_momentum_cap_and_tie():
    momenta = np.array([[3, 0, 3, 0], [2, 1, 0, 0], [1, -1, 0, 0]], dtype="f4")
    stats, _, kept = inspect_chunk(momenta, np.array([0, 3]), cap=2)
    assert stats["particles"] == 2 and stats["cut_ties"] == 1
    assert len(kept) == 1 and len(kept[0]) == 2
    np.testing.assert_array_equal(kept[0][0], momenta[0])
    with pytest.raises(ValueError):
        inspect_chunk(momenta, np.array([0, 0, 3]))


def test_direct_pair_formula_and_negative_mass_counts():
    # The first jet has mass 4. In the second, the first two particles sum to p²=-12.
    physical = np.array([[2, 2, 0, 0], [2, -2, 0, 0]], dtype="f4")
    spacelike = np.array([[1, 2, 0, 0], [1, 2, 0, 0], [4, -4, 0, 0]], dtype="f4")
    stats = pair_errors([physical])
    assert stats["n"] == 1
    for errors in stats["absolute_log_errors"].values():
        assert errors["max"] < 1e-6
    stats = pair_errors([physical, spacelike])
    assert stats["n"] == 4 and stats["negative_direct"] == 1
    assert stats["any_spacelike"] == 3
    assert stats["absolute_log_errors"]["hard_fp64"]["max_no_spacelike"] < 1e-10
    assert stats["absolute_log_errors"]["smooth_fp64"]["max"] > 0.1
