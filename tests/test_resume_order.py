"""Compare uninterrupted training to a simulated crash between validation checkpoints."""

import logging

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from collider_ml.data.datasets import (
    JetCollator,
    ThreadedPrefetchLoader,
    WithinMacroBatchLengthSampler,
    build_synthetic_top_dataset,
)
from collider_ml.pipeline import training_identity
from collider_ml.training import trainer
from collider_ml.training.losses import CompositeJetLoss


class SmallClassifier(nn.Module):
    """Expose the actual training row order and exercise stochastic gradients."""

    expects_batch_dict = True

    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Dropout(0.35), nn.Linear(4, 2))
        self.seen = []

    def forward(self, batch, return_features=False):
        if self.training:
            self.seen += batch["indices"].tolist()
        x = batch["fourmomenta"].sum(1) / 600
        return self.head(x)


def fit(directory, mode, run_id, capture=None, schedule_steps=None):
    """Train past an epoch boundary. Always use the same total cosine horizon."""
    torch.manual_seed(14)
    ds = build_synthetic_top_dataset(n_jets=32, seed=18)
    val = DataLoader(
        build_synthetic_top_dataset(n_jets=12, seed=5), batch_size=6, collate_fn=JetCollator()
    )
    if mode == "shuffle":
        loader = DataLoader(ds, batch_size=4, shuffle=True, collate_fn=JetCollator())
    else:
        loader = DataLoader(
            ds,
            batch_sampler=WithinMacroBatchLengthSampler(ds.jet_lengths(), 4, 2),
            collate_fn=JetCollator(),
        )
        if mode == "prefetch":
            loader = ThreadedPrefetchLoader(loader, prefetch_count=2)
    model = SmallClassifier()
    cfg = trainer.TrainConfig(
        run_id=run_id,
        max_steps=6,
        schedule_steps=schedule_steps,
        warmup_steps=1,
        batch_size=4,
        grad_accum_steps=2,
        val_interval_steps=2,
        log_interval_steps=1,
        device="cpu",
        checkpoint_dir=str(directory / "weights"),
        logs_dir=str(directory / "logs"),
    )
    trainer.train_model(
        model,
        loader,
        val,
        torch.optim.AdamW(model.parameters()),
        CompositeJetLoss(),
        cfg,
        logging.getLogger("resume-test"),
        on_validation=capture,
    )
    return model


def test_short_fit_uses_only_the_prefix_of_the_specified_learning_rates(tmp_path):
    """Distinguish a truncated run from a compressed schedule that decays to its floor."""
    import json
    import math

    fit(tmp_path, "shuffle", "short", schedule_steps=100)
    events = (tmp_path/"logs"/"short_metrics.jsonl").read_text().splitlines()
    observed = [e["lr"] for e in map(json.loads, events) if "lr" in e]
    reference = [0.001] + [
        .001 * (.01 + .495 * (1 + math.cos(math.pi * index/99))) for index in range(5)
    ]
    assert observed == pytest.approx(reference)
    with pytest.raises(ValueError, match="horizon"):
        fit(tmp_path, "shuffle", "invalid", schedule_steps=5)


@pytest.mark.parametrize("failure", ["gradient", "loss"])
def test_nonfinite_fit_never_reaches_optimizer(tmp_path, monkeypatch, failure):
    """Even a nonfinite loss with a finite derivative must stop the update."""
    original = CompositeJetLoss.forward

    def broken(*args, **kwargs):
        loss, parts = original(*args, **kwargs)
        if failure == "loss":
            parts["loss_total"] = float("inf")
            return loss + float("inf"), parts
        loss.register_hook(lambda grad: grad * float("inf"))
        return loss, parts

    def forbidden(*args, **kwargs):
        pytest.fail("The invalid batch reached the optimizer")

    monkeypatch.setattr(CompositeJetLoss, "forward", broken)
    monkeypatch.setattr(torch.optim.AdamW, "step", forbidden)
    with pytest.raises((FloatingPointError, RuntimeError), match="non[- ]?finite"):
        fit(tmp_path, "shuffle", "invalid")


def test_observation_leaves_updates_and_row_order_unchanged(tmp_path):
    states = {}

    def observe(step, model, batch):
        assert batch["indices"].tolist() == list(range(12))
        assert batch["logits"].shape == (12, 2)
        states[step] = {k: v.clone() for k, v in model.state_dict().items()}

    direct = fit(tmp_path, "prefetch", "reference")
    saved = fit(tmp_path, "prefetch", "observed", observe)
    assert list(states) == [2, 4, 6]
    assert direct.seen == saved.seen
    torch.testing.assert_close(direct.state_dict(), states[6], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("mode", "at"), [("prefetch", 2), ("shuffle", 2), ("length", 2), ("prefetch", 4)]
)
def test_crash_replays_identical_examples_and_parameters(tmp_path, monkeypatch, mode, at):
    """Crash mid-epoch or at a boundary, including the gap between the two file writes."""
    original = fit(tmp_path, mode, "reference")
    save = trainer._save_checkpoint_atomic

    def interrupt(path, payload):
        save(path, payload)
        if path.name == "latest.pt" and payload["global_step"] == at:
            raise OSError("simulated crash")

    with monkeypatch.context() as override:
        override.setattr(trainer, "_save_checkpoint_atomic", interrupt)
        with pytest.raises(OSError, match="simulated crash"):
            fit(tmp_path, mode, "split")
    again = fit(tmp_path, mode, "split")
    assert original.seen[8 * at :] == again.seen
    torch.testing.assert_close(original.state_dict(), again.state_dict(), atol=0, rtol=0)

    def state(name, leaf):
        return torch.load(tmp_path / "weights" / name / leaf, weights_only=False)

    for leaf in ("best.pt", "latest.pt"):
        expected, actual = state("reference", leaf), state("split", leaf)
        for field in ("global_step", "best_step", "epoch", "model_state", "optimizer_state"):
            torch.testing.assert_close(expected[field], actual[field], atol=0, rtol=0)


def test_training_identity_changes_with_data_and_hyperparameters():
    """Even a matching row count and class balance cannot identify a training stream."""
    data = {"train_ds": build_synthetic_top_dataset(32), "val_ds": build_synthetic_top_dataset(12)}
    settings = {"seed": 42, "model": {"dropout_prob": 0.1}}
    original = training_identity(settings, data)
    assert original != training_identity({**settings, "seed": 19}, data)
    assert original != training_identity({**settings, "model": {"dropout_prob": 0.2}}, data)
    data["train_ds"].p4_flat[1, 0] += 1
    assert original != training_identity(settings, data)
