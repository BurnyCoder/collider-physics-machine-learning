"""Numerical and adversarial checks of the independent first-batch reconstruction."""

import numpy as np
import pytest
import torch

from collider_ml.evaluation.control_replay import compare_step, eager_step, prepare_batch


class FirstEnergy(torch.nn.Module):
    """An analytically soluble binary classifier, with inputs restricted to the public features."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.5))

    def forward(self, *, fourmomenta, scalars, mask, is_spurion):
        z = self.weight * fourmomenta[:, 0, 0]
        return torch.stack([z * 0, z], dim=1)


def test_first_step_norm_against_derivative_and_distinct_label_assignments():
    model = FirstEnergy()
    x = torch.arange(1, 5, dtype=torch.float32)
    y = torch.tensor([1, 1, 0, 0])
    h = []
    for i in (0, 2):
        part = x[i:i+2].reshape(2, 1, 1).expand(2, 5, 4)
        batch = {
            "fourmomenta": part, "scalars": part, "mask": part[..., 0] > 0,
            "is_spurion": part[..., 0] < 0, "indices": torch.arange(2),
            "labels": 1 - y[i:i+2],
        }
        features = prepare_batch(batch, torch.device("cpu"))
        assert set(features) == {"fourmomenta", "scalars", "mask", "is_spurion"}
        assert features["mask"].sum().item() == 10
        assert not features["fourmomenta"][:, 5:].any()
        h.append((features, y[i:i+2], 1 - y[i:i+2]))
    values = eager_step(model, h)
    for name, labels in (("assigned", y), ("original", 1-y)):
        row = values[name]
        # d(loss)/d(w) = mean(x * (sigmoid(w*x)-y)) for this classifier.
        z = x.double() / 2
        expected = float(torch.mean(x * (torch.sigmoid(z) - labels)).abs())
        assert row["grad_norm"] == pytest.approx(expected, abs=1e-6)
        assert row["loss_ce"] == pytest.approx(np.logaddexp(0, ((1-2*labels) * z).numpy()).mean())
        assert row["identity_error"] < 1e-6
    assert model.weight.item() == 0.5
    assert model.weight.grad is None
    observed = {"loss_ce": round(values["assigned"]["loss_ce"], 5),
                "grad_norm": round(values["assigned"]["grad_norm"], 4)}
    assert compare_step(observed, values)["status"] == "assigned only"
    assert compare_step(observed, dict.fromkeys(values, values["assigned"]))["status"] == "ambiguous"
    assert compare_step(observed, dict.fromkeys(values, values["original"]))["status"] == "inspect"
    with pytest.raises(ValueError):
        compare_step({**observed, "loss_ce": float("nan")}, values)
