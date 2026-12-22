"""Independent gradient and update checks against calculus and PyTorch AdamW."""

import math

import pytest
import torch

from collider_ml.data.lorentz import signed_log1p
from collider_ml.training.optimizers import SplitBlockMuon


def test_signed_log_at_and_around_the_origin():
    """Both one-sided derivatives converge to one, including for a zero contraction."""
    x = torch.tensor([-12.0, -0.02, -0.0, 0.0, 0.02, 12.0], dtype=torch.float64, requires_grad=True)
    y = signed_log1p(x)
    torch.testing.assert_close(y, x.sign() * x.abs().log1p(), atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], 1 / (1 + x.abs()))
    assert torch.autograd.gradcheck(signed_log1p, (x,))


@pytest.mark.parametrize("sparse_steps", [False, True])
def test_auxiliary_adamw_matches_torch_with_skipped_gradients(sparse_steps):
    """PyTorch uses a bias correction for each parameter's own number of updates."""
    params = [torch.nn.Parameter(torch.tensor([0.3, -0.2], dtype=torch.float64)) for _ in range(2)]
    reference = [torch.nn.Parameter(p.detach().clone()) for p in params]
    split = SplitBlockMuon([{"params": params, "lr": 0.02, "weight_decay": 0.15}])
    native = torch.optim.AdamW(reference, lr=0.02, weight_decay=0.15, betas=(0.9, 0.95), foreach=False)
    for step in range(6):
        for i, (x, y) in enumerate(zip(params, reference, strict=True)):
            grad = torch.tensor([step - 2.5, 1 + i], dtype=x.dtype)
            if sparse_steps and step in (1, 4) and i == (step % 2):
                grad = None
            x.grad = y.grad = grad
        split.step()
        native.step()
        for x, y in zip(params, reference, strict=True):
            torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-12)


def test_muon_split_nesterov_against_scalar_polynomial():
    """On a diagonal block the matrix recurrence reduces to a scalar quintic per entry."""
    w = torch.nn.Parameter(torch.zeros(6, 2))
    opt = SplitBlockMuon([{"params": [w], "use_muon": True, "split_chunks": 3}], lr=0.002, weight_decay=0.1)
    expected = torch.zeros_like(w, dtype=torch.float64)
    momentum = torch.zeros_like(expected)
    for factor in (1, -0.8, 2.3):
        w.grad = torch.cat([torch.diag(torch.tensor([float(i), factor])) for i in [1, 2, 4]])
        momentum = 0.95 * momentum + w.grad
        g = w.grad + 0.95 * momentum
        expected *= 1 - 0.002 * 0.1
        for i, chunk in enumerate(g.chunk(3)):
            a, b = chunk.diagonal().tolist()
            norm = math.hypot(a, b) + 1e-7
            for j, entry in enumerate((a, b)):
                x = entry / norm
                for _ in range(5):
                    x = 3.4445 * x - 4.775 * x**3 + 2.0315 * x**5
                expected[2 * i + j, j] -= 0.002 * x
        opt.step()
        torch.testing.assert_close(w, expected.float(), atol=1e-7, rtol=1e-5)
