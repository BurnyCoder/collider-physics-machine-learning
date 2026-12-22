"""Independent kinematic and derivative checks for the declared group action."""

import pytest
import torch

from collider_ml.data.lorentz import (
    minkowski_metric,
    pure_boost_matrix,
    random_lorentz_transform,
    rest_frame_boost_matrix,
)
from collider_ml.models.lund_bias import (
    PairwiseAttentionBiasEncoder,
    compute_rest_frame_lund_features,
)


@pytest.mark.parametrize("speed", [1.0, 1.01, float("nan"), 1.0 - 1e-14])
def test_reject_invalid_boost_instead_of_clipping_only_gamma(speed):
    """Changing gamma without beta breaks B^T g B = g. Reject above the public limit."""
    with pytest.raises(ValueError, match="velocity"):
        pure_boost_matrix(torch.tensor([speed, 0, 0], dtype=torch.float64))


def test_boost_domain_and_reversal():
    """Boost a future-timelike total to rest. A null total has no rest frame."""
    p = torch.tensor([13.0, 3.0, 4.0, 0.0], dtype=torch.float64)
    beta = p[1:] / p[0]
    b = pure_boost_matrix(beta)
    g = torch.diag(minkowski_metric(dtype=p.dtype))
    torch.testing.assert_close(b.T @ g @ b, g)
    torch.testing.assert_close(b @ p, p.new_tensor([12.0, 0, 0, 0]))
    torch.testing.assert_close(pure_boost_matrix(-beta) @ b, torch.eye(4, dtype=p.dtype))
    torch.testing.assert_close(rest_frame_boost_matrix(p), b)
    torch.testing.assert_close(rest_frame_boost_matrix(p.new_tensor([1, 0, 0, 1])), torch.eye(4, dtype=p.dtype))
    for maximum in (-0.1, 1.1):
        with pytest.raises(ValueError, match="max_beta"):
            random_lorentz_transform((2,), max_beta=maximum)


def test_orientation_and_time_orientation_have_distinct_domains():
    """Spatial reflection preserves the rest construction. Time reversal violates its energy condition."""
    p = torch.tensor([[[9, 3, 4, 0], [8, 2, -3, 2], [5, -2, 1, 1]]], dtype=torch.float64)
    mask = torch.ones(1, 3, dtype=torch.bool)
    f = compute_rest_frame_lund_features(p, mask)[0]
    reflected = p * p.new_tensor([1, -1, 1, 1])
    torch.testing.assert_close(f, compute_rest_frame_lund_features(reflected, mask)[0])
    assert not torch.allclose(f, compute_rest_frame_lund_features(-p, mask)[0])


def test_pair_initial_gradient_is_only_at_output():
    """At a zero final affine map the chain rule gives zero gradients in the hidden trunk."""
    torch.manual_seed(4)
    layer = PairwiseAttentionBiasEncoder(2, checkpoint_mlp=False)
    p = torch.tensor([[[5.0, 3, 4, 0], [5, -3, -4, 0]]])
    gate = torch.nn.Parameter(torch.ones(2))
    bias = layer(p, torch.ones((1, 2), dtype=torch.bool))
    assert torch.count_nonzero(bias) == 0
    (bias * gate[None, :, None, None]).sum().backward()
    assert torch.count_nonzero(gate.grad) == 0
    for name, parameter in layer.named_parameters():
        assert bool(torch.count_nonzero(parameter.grad)) == name.startswith("fc_out.")
