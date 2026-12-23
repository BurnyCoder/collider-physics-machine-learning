"""Only request a write when the exact Hub release type is absent."""

import runpy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from collider_ml.publication.data import ROOT


def listing(kind, name):
    """Match the item metadata returned by HfApi.get_collection."""
    return SimpleNamespace(items=[SimpleNamespace(item_type=kind, item_id=name)])


@pytest.mark.parametrize("kind", ["model", "dataset"])
def test_verify_existing_member_is_read_only(kind):
    script = runpy.run_path(ROOT / "scripts/publish_study.py")
    api = Mock()
    api.get_collection.return_value = listing(kind, "author/x")
    for publish in (True, False):
        script["ensure_member"](api, kind, "author/x", publish)
    api.add_collection_item.assert_not_called()


def test_add_missing_type_only_with_publication_and_check_result():
    script = runpy.run_path(ROOT / "scripts/publish_study.py")
    ensure = script["ensure_member"]
    api = Mock()
    wrong = listing("dataset", "author/x")
    api.get_collection.return_value = wrong
    with pytest.raises(ValueError):
        ensure(api, "model", "author/x", False)
    api.add_collection_item.assert_not_called()
    api.get_collection.side_effect = [wrong, listing("model", "author/x")]
    ensure(api, "model", "author/x", True)
    api.add_collection_item.assert_called_once_with(
        script["SLUG"], item_id="author/x", item_type="model", exists_ok=True,
    )
    api.get_collection.side_effect = [wrong, listing("model", "author/y")]
    with pytest.raises(ValueError):
        ensure(api, "model", "author/x", True)
