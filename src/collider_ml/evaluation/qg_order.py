"""Verify the frozen columns and independently reconstruct all QG optimizer inputs."""

import hashlib
import json

import numpy as np

from .qg_followup import DIRECTORY


def columns(labels, lengths):
    """Use one byte per verified binary label and per capped constituent count."""
    if (
        labels.ndim != 1 or lengths.shape != labels.shape or labels.dtype.kind not in "iu"
        or lengths.dtype.kind not in "iu" or not len(labels) or not np.isin(labels, [0, 1]).all()
        or lengths.min() < 1 or lengths.max() > 128
    ):
        raise ValueError("Invalid training labels or constituent counts")
    return {
        "labels_sha256": hashlib.sha256(labels.astype("u1")).hexdigest(),
        "lengths_sha256": hashlib.sha256(lengths.astype("u1")).hexdigest(),
        "size": len(labels),
    }


def check_columns(labels, lengths, expected=None):
    """Class balance alone would not reveal a reassignment of targets to rows."""
    if expected is None:
        expected = json.loads((DIRECTORY / "training_columns.json").read_bytes())
    if columns(labels, lengths) != expected:
        raise ValueError("Unexpected row-level QG labels or constituent counts")


def replay_order(order, lengths, states, macro):
    """Reconstruct the loader from its CPU state, with no global random draws.

    DataLoader takes one int64 base seed even with zero workers. See
    https://github.com/pytorch/pytorch/blob/v2.11.0/torch/utils/data/dataloader.py
    https://docs.pytorch.org/docs/2.11/generated/torch.Generator.html
    https://numpy.org/doc/stable/reference/generated/numpy.argsort.html
    """
    import torch

    if (
        macro < 1 or lengths.ndim != 1 or not len(lengths) or len(lengths) % macro
        or states.ndim != 2 or states.dtype != np.uint8 or not len(states)
        or order.shape != (len(states)*len(lengths),)
    ):
        raise ValueError("Need one CPU state per complete epoch")
    for state, used in zip(states, order.reshape(len(states), -1), strict=True):
        # The sampler in data/datasets.py sorts independently within each update.
        # Reconstruct the whole matrix with a stable vectorized sort instead.
        rng = torch.Generator(device="cpu").set_state(torch.from_numpy(state.copy()))
        torch.empty((), dtype=torch.int64).random_(generator=rng)
        draw = torch.randperm(len(lengths), generator=rng).numpy().reshape(-1, macro)
        rank = np.argsort(lengths[draw], axis=1, kind="stable")
        expected = np.take_along_axis(draw, rank, axis=1).ravel()
        if not np.array_equal(expected, used):
            raise ValueError("The sampled optimizer inputs differ from the ordered training trace")
