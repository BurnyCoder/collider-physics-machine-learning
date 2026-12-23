"""A restored trajectory is not a continuous curve through overwritten steps."""

import pytest
import torch

from collider_ml.evaluation.evidence import optimizer_rate, scheduler_rate
from collider_ml.publication.trajectories import check_old, common_prefix, segments
from collider_ml.training.trainer import build_warmup_cosine_scheduler


def test_pre_and_post_update_rates_match_pytorch_with_the_final_floor():
    """Warm-up can finish at the same value as the first cosine step."""
    cfg = {"optimizer": {"lr": .1}, "training": {"max_steps": 8, "warmup_steps": 3}}
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=.1)
    schedule = build_warmup_cosine_scheduler(opt, 3, 8)
    logs = []
    for step in range(1, 9):
        assert optimizer_rate(cfg, step) == pytest.approx(opt.param_groups[0]["lr"])
        opt.step()
        schedule.step()
        logs.append([step, 1., opt.param_groups[0]["lr"]])
        assert scheduler_rate(cfg, step) == pytest.approx(logs[-1][-1])
    assert scheduler_rate(cfg, 8) == pytest.approx(.001)
    assert check_old(cfg, logs) == 1
    logs[0][-1] = optimizer_rate(cfg, 1)
    with pytest.raises(ValueError):
        check_old(cfg, logs)
    for step in [0, 9]:
        with pytest.raises(ValueError):
            optimizer_rate(cfg, step)


def test_second_attempt_at_the_same_step_starts_a_new_curve():
    records = [{"step": i} for i in [3, 6, 6, 8, 2, 4]]
    parts = list(segments(records))
    assert [[r["step"] for r in p] for p in parts] == [[3, 6], [6, 8], [2, 4]]
    assert list(segments([])) == []


def test_first_difference_is_in_log_order_and_rejects_misaligned_rows():
    old = [[1, .6, .05], [3, .7, .05], [5, .4, .05]]
    new = [[1, .6], [3, .8], [5, .4], [7, .2]]
    assert common_prefix(old, new) == (3, 1, 3)
    assert common_prefix(old[:1], new) == (1, 1, None)
    with pytest.raises(ValueError):
        common_prefix(old, new[1:])
