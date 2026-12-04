"""The search surface of an indexed store, and of the views that keep one beneath them.

An ``IndexedKvStore`` answers ``search``, ``search_hits``, ``indexes`` and
``via``. A fallback in front of it, a mirror of it and a read-only view of it
keep it as their authority — every record its indexes know is one it holds — so
they answer the same, typed the same, and keep answering when scoped or wrapped
again. :class:`Searchable` is that surface, written once: hits come from the
indexes attached below, and values are read through the view searched.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Literal, cast, overload

from kvtsjl.exceptions import KvStoreIndexError
from kvtsjl.index.logical.abc import Index, IndexHit
from kvtsjl.store.compose.fallback import CoalescedKvStore
from kvtsjl.store.compose.mirror import MirrorKvStore
from kvtsjl.store.compose.readonly import ReadonlyKvStore
from kvtsjl.store.logical import KvStore
from kvtsjl.store.schema.policy import SyncPolicy
from kvtsjl.store.schema.ttl import CopyClock

if TYPE_CHECKING:
    from kvtsjl.store.readable import ReadableKvStore


class Searchable[K, V, ViaT](ABC):
    """Search over the indexes of the indexed store this one is, or keeps beneath it."""

    @abstractmethod
    def _indexed(self) -> Searchable[K, V, ViaT]:
        """The indexed store whose indexes answer for this one."""

    # What the indexed store knows; it says, and every view above asks it.

    def _answering[Q, M](self, index: Index[Q, K, V, M]) -> Index[Q, K, V, M]:
        """The attached index that answers for ``index`` here, or refuse."""
        return self._indexed()._answering(index)

    def _attached(self) -> tuple[Index[Any, K, V, Any], ...]:
        return self._indexed()._attached()

    def _attached_default(self) -> Index[Any, K, V, Any] | None:
        return self._indexed()._attached_default()

    def _via_bundle(self) -> ViaT | None:
        return self._indexed()._via_bundle()

    @property
    def via(self) -> ViaT | None:
        """The bundle the indexes were attached as, each searchable by name."""
        return self._via_bundle()

    @property
    def indexes(self) -> tuple[Index[Any, K, V, Any], ...]:
        return self._attached()

    @property
    def default_index(self) -> Index[Any, K, V, Any] | None:
        return self._attached_default()

    def search_hits[Q, M](
        self, index: Index[Q, K, V, M], query: Q, *, limit: int = 100
    ) -> list[IndexHit[K, M]]:
        """The keys ``index`` finds for ``query``, with what it keeps for each."""
        return list(self._answering(index).search(query, limit=limit))

    def _hydrate(
        self,
        index: Index[Any, K, V, Any],
        query: object,
        *,
        limit: int,
        include_keys: bool,
    ) -> list[V] | list[tuple[K, V]]:
        hits = self.search_hits(index, query, limit=limit)
        if not hits:
            return []
        keys = [hit.key for hit in hits]
        found = cast("ReadableKvStore[K, V]", self).batch_get(keys)
        if include_keys:
            return [(key, found[key]) for key in keys if key in found]
        return [found[key] for key in keys if key in found]

    @overload
    def search[Q, M](
        self,
        index: Index[Q, K, V, M],
        query: Q,
        /,
        *,
        limit: int = 100,
        include_keys: Literal[False] = False,
    ) -> list[V]: ...

    @overload
    def search[Q, M](
        self,
        index: Index[Q, K, V, M],
        query: Q,
        /,
        *,
        limit: int = 100,
        include_keys: Literal[True],
    ) -> list[tuple[K, V]]: ...

    @overload
    def search(
        self,
        query: object,
        /,
        *,
        limit: int = 100,
        include_keys: Literal[False] = False,
    ) -> list[V]: ...

    @overload
    def search(
        self,
        query: object,
        /,
        *,
        limit: int = 100,
        include_keys: Literal[True],
    ) -> list[tuple[K, V]]: ...

    def search(
        self,
        index_or_query: Index[Any, K, V, Any] | object,
        query: object | None = None,
        /,
        *,
        limit: int = 100,
        include_keys: bool = False,
    ) -> list[V] | list[tuple[K, V]]:
        """The values ``index`` finds for ``query``, in its order, read through this store.

        ``search(query)`` uses the default index — the only one, when one was
        attached.
        """
        if query is None:
            default = self.default_index
            if default is None:
                raise KvStoreIndexError(
                    "no default index; use search(index, query) or indexed(single)"
                )
            return self._hydrate(default, index_or_query, limit=limit, include_keys=include_keys)
        if not isinstance(index_or_query, Index):
            raise TypeError("search(index, query) requires an Index as the first argument")
        return self._hydrate(
            cast("Index[Any, K, V, Any]", index_or_query),
            query,
            limit=limit,
            include_keys=include_keys,
        )


class KeepsSearch[K, V, ViaT](Searchable[K, V, ViaT], ABC):
    """A writable searchable store: the views kept over it stay searchable."""

    def fallback_read(
        self,
        secondary: KvStore[K, V],
        *,
        promote: bool = True,
        copy_clock: CopyClock = CopyClock.RECORD,
    ) -> SearchableFallbackKvStore[K, V, ViaT]:
        """As ``KvStore.fallback_read``, searchable: a promotion is indexed below."""
        return SearchableFallbackKvStore[K, V, ViaT](
            cast("KvStore[K, V]", self), secondary, promote=promote, copy_clock=copy_clock
        )

    def mirror(
        self,
        secondary: KvStore[K, V],
        *,
        sync_policy: SyncPolicy = SyncPolicy.REQUIRED,
    ) -> SearchableMirrorKvStore[K, V, ViaT]:
        """As ``KvStore.mirror``, searchable."""
        return SearchableMirrorKvStore[K, V, ViaT](
            cast("KvStore[K, V]", self), secondary, sync_policy=sync_policy
        )

    def readonly(self) -> SearchableReadonlyKvStore[K, V, ViaT]:
        """As ``KvStore.readonly``, searchable: a search writes nothing."""
        return SearchableReadonlyKvStore[K, V, ViaT](cast("KvStore[K, V]", self))


class SearchableFallbackKvStore[K, V, ViaT](KeepsSearch[K, V, ViaT], CoalescedKvStore[K, V]):
    """``fallback_read`` over a searchable store."""

    def _indexed(self) -> Searchable[K, V, ViaT]:
        return cast("Searchable[K, V, ViaT]", self._primary)._indexed()


class SearchableMirrorKvStore[K, V, ViaT](KeepsSearch[K, V, ViaT], MirrorKvStore[K, V]):
    """``mirror`` of a searchable store."""

    def _indexed(self) -> Searchable[K, V, ViaT]:
        return cast("Searchable[K, V, ViaT]", self._primary)._indexed()


class SearchableReadonlyKvStore[K, V, ViaT](Searchable[K, V, ViaT], ReadonlyKvStore[K, V]):
    """``readonly`` view of a searchable store."""

    def _indexed(self) -> Searchable[K, V, ViaT]:
        return cast("Searchable[K, V, ViaT]", self._underlying)._indexed()
