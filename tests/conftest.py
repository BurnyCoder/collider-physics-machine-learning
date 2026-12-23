"""Use one verified copy of the complete public study for read-only assertions."""

from copy import deepcopy

import pytest


@pytest.fixture(scope="session")
def checked_publication():
    """Run all archive, hash, row and score checks once for this checkout."""
    from collider_ml.publication.data import load_study

    return load_study()


@pytest.fixture
def study(checked_publication):
    """Keep isolation even if a test changes a nested example or metric."""
    return deepcopy(checked_publication)
