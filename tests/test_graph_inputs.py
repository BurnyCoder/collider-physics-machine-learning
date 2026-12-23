"""Ensure graph replay cannot silently repeat, cast or retain the wrong training targets."""

import pytest
import torch

from collider_ml.training.cuda_graphs import (
    BucketedCUDAGraphTrainRunner,
    _copy_into_static_inputs,
    _make_dummy_static_inputs,
)
from collider_ml.training.losses import CompositeJetLoss


def cpu_inputs():
    """Pad into a larger bucket, leaving nonzero dummy data in the tail before the copy."""
    return [
        _make_dummy_static_inputs(4, width, 4, torch.device("cpu")) for width in (6, 9)
    ]


@pytest.mark.parametrize("bad", ["short", "cast", "absent", "mask", "scalars", "bucket"])
def test_no_broadcasting_or_casts(bad):
    batch, buffers = cpu_inputs()
    if bad == "short":
        batch["labels"] = torch.tensor([1])
    elif bad == "cast":
        batch["labels"] = batch["labels"].float() + 0.1
    elif bad == "absent":
        del buffers["labels"]
    elif bad == "mask":
        batch["mask"] = batch["mask"][:1]
    elif bad == "scalars":
        batch["scalars"] = batch["scalars"][:, :, :1]
    else:
        batch, buffers = buffers, batch
    before = {name: x.clone() for name, x in buffers.items()}
    with pytest.raises(ValueError):
        _copy_into_static_inputs(buffers, batch)
    for name in buffers:
        assert torch.equal(buffers[name], before[name])


def test_every_target_replaced_and_padding_cleared():
    batch, buffers = cpu_inputs()
    batch["labels"] = 1 - buffers["labels"]
    _copy_into_static_inputs(buffers, batch)
    assert torch.equal(buffers["labels"], batch["labels"])
    for key in ("fourmomenta", "scalars", "mask", "is_spurion"):
        assert torch.equal(batch[key], buffers[key][:, :6])
        assert not buffers[key][:, 6:].any()
    # Assessment copies must not even require labels.
    del batch["labels"], buffers["labels"]
    _copy_into_static_inputs(buffers, batch, include_labels=False)


class EnergyHead(torch.nn.Module):
    """Minimal counterexample with nonconstant logits and one learnable coefficient."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.5))

    def forward(self, *, fourmomenta, scalars, mask, is_spurion, return_features):
        energy = (fourmomenta[:, :, 0] * mask).sum(dim=1) / 100
        return torch.stack([energy * 0, self.weight * energy], dim=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA graph replay")
def test_replay_uses_changed_targets_for_eager_equivalent_loss_and_gradient():
    """Alternate all labels on identical inputs, then return to the first labels."""
    device = torch.device("cuda")
    model = EnergyHead().to(device)
    # Use distinct parameters for the independent eager graph. Sharing a leaf
    # across streams can retain a previous AccumulateGrad node after capture.
    eager = EnergyHead().to(device)
    eager.load_state_dict(model.state_dict())
    graph = BucketedCUDAGraphTrainRunner(
        model, CompositeJetLoss(), 4, 1, 4, device, buckets=(9,),
    )
    batch = _make_dummy_static_inputs(4, 6, 4, device)
    seen = []
    for label in (0, 1, 0):
        batch["labels"].fill_(label)
        # Compare with fresh eager gradients while preserving the captured gradient storage.
        x = {name: batch[name] for name in ("fourmomenta", "scalars", "mask", "is_spurion")}
        logits = eager(**x, return_features=False)
        loss = torch.nn.functional.cross_entropy(logits, batch["labels"])
        grad = torch.autograd.grad(loss, eager.weight)[0]
        model.zero_grad(set_to_none=False)
        total, ce = graph.step_microbatch(batch)
        torch.testing.assert_close(total, loss)
        torch.testing.assert_close(ce, loss)
        torch.testing.assert_close(model.weight.grad, grad)
        seen.append((total.item(), grad.item()))
    assert seen[0] == seen[2]
    assert seen[0][0] > seen[1][0] and seen[0][1] > 0 > seen[1][1]
    graph.clear()



def test_training_stream_waits_for_each_new_bucket(monkeypatch):
    """Simulate an input queue taking arbitrarily long before every warm-up.

    A wait covers only work already submitted when the wait was registered.
    https://github.com/pytorch/pytorch/blob/v2.11.0/torch/cuda/streams.py#L58-L74
    """
    from contextlib import contextmanager, nullcontext
    from types import SimpleNamespace

    from collider_ml.training import cuda_graphs

    producer = SimpleNamespace(queued=0, wait_stream=lambda stream: None)

    class Consumer:
        queued = 0

        def wait_stream(self, other):
            self.queued = other.queued

    def prepare(*args, **kwargs):
        result = _make_dummy_static_inputs(*args, **kwargs)
        producer.queued += 1
        return result

    @contextmanager
    def warm_up(stream):
        assert stream.queued == producer.queued, "Warm-up can read an unfinished input"
        yield

    # Exercise the actual sequence of calls for two buckets, substituting queues
    # and CPU tensors so a fast driver cannot hide a missing ordering constraint.
    monkeypatch.setattr(cuda_graphs, "_make_dummy_static_inputs", prepare)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda **kw: producer)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: Consumer())
    monkeypatch.setattr(torch.cuda, "stream", warm_up)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", object)
    monkeypatch.setattr(torch.cuda, "graph", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kw: nullcontext())
    model = EnergyHead()
    BucketedCUDAGraphTrainRunner(model, CompositeJetLoss(), 4, 1, 4, torch.device("cpu"), buckets=(6, 9))
    assert producer.queued == 2 and model.weight.grad.item() == 0
