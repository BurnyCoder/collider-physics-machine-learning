"""Lock training order, panel choice and equal use of each arm in the blocked design."""

import numpy as np
import pytest


def test_seeds_positions_and_locked_endpoint():
    from collider_ml.evaluation.factorial import (
        CODES,
        SEEDS,
        cell_spec,
        config,
        schedule,
    )

    assert SEEDS == (1491883002, 1592698377, 15324323, 2147167773, 1403467358, 1785332468, 1121982622, 1285844343)
    assert CODES == ("11", "00", "10", "01")
    assert len(set(schedule())) == 32
    assert schedule()[:4] == [(SEEDS[0], k) for k in CODES]
    for pos in range(4):
        keys = [code for _, code in schedule()[pos::4]]
        assert all(keys.count(k) == 2 for k in CODES)
    for i, (seed, code) in enumerate(schedule(), 1):
        assert cell_spec(i) == (seed, code)
        cfg = config(i)
        assert cfg["seed"] == seed and cfg["run_id"].endswith(f"{seed}_{code}")
        assert cfg["training"]["schedule_steps"] == 100_000
        assert cfg["training"]["max_steps"] == cfg["training"]["val_interval_steps"] == 2_500
        assert cfg["training"]["warmup_steps"] == 1_000
        assert cfg["training"]["max_val_batches"] * 64 == 32_000
        assert cfg["data"]["within_macrobatch_sort"] is False
        assert cfg["factorial"] == {"coupling": int(code[0]), "pair": int(code[1])}
    for i in [0, -1, 33, True, 1.5]:
        with pytest.raises(ValueError):
            cell_spec(i)


def test_remove_later_training_copies_and_match_every_validation_definition():
    from collider_ml.evaluation.factorial_inputs import lock_rows, order_for
    from collider_ml.evaluation.generator_inputs import CHECKS

    train, val = np.array([3, 4, 4, 2, 6, 8, 8]), np.array([9, 3, 9, 1, 2, 7, 1, 11, 12])
    keys = {k: (train, val) for k in CHECKS}
    keep = np.array([1, 0, 0, 1, 0, 1, 0, 1, 1], dtype=bool)
    ids, panel, _ = lock_rows(keys, keep, start=2, size=3)
    np.testing.assert_array_equal(ids, [0, 1, 3, 4, 5])
    np.testing.assert_array_equal(panel, [3, 5, 7])
    order = order_for(ids, 42, size=4)
    np.testing.assert_array_equal(order, np.random.default_rng(42).permutation(ids)[:4])
    for invalid in [np.array([3, 1, 5]), np.array([1, 1, 2]), ids[:1], ids.astype(float)]:
        with pytest.raises(ValueError):
            order_for(invalid, 42, size=2)
    for key in CHECKS:
        # A match under only the capped definition must also stop the experiment.
        wrong = val.copy()
        wrong[7] = 4
        with pytest.raises(ValueError):
            lock_rows({**keys, key: (train, wrong)}, keep, start=2, size=3)
    with pytest.raises(ValueError):
        lock_rows(keys, keep, start=8, size=2)
    with pytest.raises(ValueError):
        lock_rows(keys, ~keep, start=2, size=3)
