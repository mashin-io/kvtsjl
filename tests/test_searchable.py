"""A view that keeps an indexed store beneath it searches as that store does.

``fallback_read``, ``mirror`` and ``readonly`` keep the store they wrap as the
authority, so every record its indexes know is one they hold. They answer
``search``, ``search_hits``, ``indexes`` and ``via``, typed as the indexed
store is, read the values through themselves, and keep answering when scoped
or wrapped again.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import assert_type

import pytest

from kvtsjl import KvSet, KvStoreReadOnlyError, MemoryKvStore, MemoryTermIndex, SerDe
from kvtsjl.store.compose.searchable import (
    SearchableFallbackKvStore,
    SearchableMirrorKvStore,
    SearchableReadonlyKvStore,
)


def _words(_key: str, value: str) -> list[str]:
    return value.split()


@dataclass
class Find:
    words: MemoryTermIndex[str, str]


def _store(name: str) -> MemoryKvStore[str, str, str, bytes]:
    kvset = KvSet.with_str_keys(name, value_serde=SerDe.utf8_bytes(), scope_schema=("tenant",))
    return MemoryKvStore(kvset)


def test_a_fallback_over_an_indexed_store_searches_and_indexes_what_it_promotes() -> None:
    find = Find(MemoryTermIndex[str, str](terms_of=_words))
    primary, legacy = _store("new").scoped(tenant="a"), _store("old").scoped(tenant="a")
    legacy.set("q2", "legacy report")
    store = primary.indexed_as(find).fallback_read(legacy)
    assert_type(store, SearchableFallbackKvStore[str, str, Find])

    assert store.search(find.words, "legacy") == []  # only the fallback holds it
    assert store.get("q2") == "legacy report"  # promoted through the indexed store
    assert store.search(find.words, "legacy") == ["legacy report"]
    via = store.via
    assert via is not None
    assert via.words("legacy") == ["legacy report"]
    assert [hit.key for hit in store.search_hits(find.words, "report")] == ["q2"]
    assert store.indexes == (find.words,)


def test_values_are_read_through_the_view_searched() -> None:
    """A hit the indexed store has lost is still found where the view finds it."""
    find = Find(MemoryTermIndex[str, str](terms_of=_words))
    primary, legacy = _store("new").scoped(tenant="a"), _store("old").scoped(tenant="a")
    indexed = primary.indexed_as(find)
    store = indexed.fallback_read(legacy, promote=False)
    store.set("q3", "q3 report")
    legacy.set("q3", "q3 report")
    primary.delete("q3")  # behind the index's back

    assert indexed.search(find.words, "report") == []
    assert store.search(find.words, "report") == ["q3 report"]


def test_a_mirror_of_an_indexed_store_searches_and_copies() -> None:
    find = Find(MemoryTermIndex[str, str](terms_of=_words))
    replica = _store("replica").scoped(tenant="a")
    store = _store("primary").scoped(tenant="a").indexed_as(find).mirror(replica)
    assert_type(store, SearchableMirrorKvStore[str, str, Find])

    store.set("q3", "q3 report")
    assert store.search(find.words, "report") == ["q3 report"]
    assert replica.get("q3") == "q3 report"


def test_a_readonly_view_searches_and_writes_nothing() -> None:
    find = Find(MemoryTermIndex[str, str](terms_of=_words))
    indexed = _store("docs").scoped(tenant="a").indexed_as(find)
    indexed.set("q3", "q3 report")
    view = indexed.readonly()
    assert_type(view, SearchableReadonlyKvStore[str, str, Find])

    assert view.search(find.words, "report") == ["q3 report"]
    with pytest.raises(KvStoreReadOnlyError):
        view.set("q4", "q4 report")  # pyright: ignore[reportAttributeAccessIssue]


def test_wrapped_again_and_scoped_it_still_searches_its_own_scope() -> None:
    find = Find(MemoryTermIndex[str, str](terms_of=_words))
    store = (
        _store("primary").indexed_as(find).fallback_read(_store("legacy")).mirror(_store("replica"))
    )
    assert_type(store, SearchableMirrorKvStore[str, str, Find])
    acme, globex = store.scoped(tenant="acme"), store.scoped(tenant="globex")
    assert type(acme) is SearchableMirrorKvStore
    acme.set("q3", "acme report")
    globex.set("q3", "globex report")

    assert acme.search(find.words, "report") == ["acme report"]
    assert globex.search(find.words, "report") == ["globex report"]
    acme_view = acme.readonly()
    assert acme_view.search(find.words, "report") == ["acme report"]
    via = acme.via
    assert via is not None
    assert via.words("report") == ["acme report"]
