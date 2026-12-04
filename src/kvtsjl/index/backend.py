"""``IndexBackend`` ABC for leaf index backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
import copy
from typing import Self

from kvtsjl.bind.namespace import CollectionBinding, NamespaceBinder, resolve_collection_binding
from kvtsjl.index.logical.abc import Index
from kvtsjl.index.schema.index_set import IndexSet
from kvtsjl.leaf.base import PhysicalBackend
from kvtsjl.schema.blob_ops import BlobOps
from kvtsjl.schema.ref import WireRef
from kvtsjl.scope import Scope
from kvtsjl.serde import SerDe


class IndexBackend[Q, K, V, D, M, ID, META, COLL, E](
    Index[Q, K, V, M],
    PhysicalBackend[K, M, ID, META, COLL],
    ABC,
):
    """Leaf index backend: ``Index`` search/sync plus ``IndexSet`` wire and medium I/O.

    Parallel to ``KvBackend`` (= ``KvStore`` + ``KvSet`` + binding). ``IndexSet`` lives
    here only — logical ``Index`` subclasses (``VectorIndex``) do not carry wire
    identity. In-memory leaves in ``backends/index`` are still ``IndexBackend``
    implementations (identity ``IndexSet``, process-local storage).

    ``E`` types envelope fields on ``M`` beyond wired ``D`` (e.g. search-only
    ``score``). Use ``EmptyEnvelope`` when ``M`` is ``D`` alone.
    """

    index_set: IndexSet[K, V, D, ID, META]

    def __init__(
        self,
        index_set: IndexSet[K, V, D, ID, META],
        *,
        scope: Scope | None = None,
        binder: NamespaceBinder[ID, COLL] | None = None,
        binding: CollectionBinding[ID, COLL] | None = None,
    ) -> None:
        self.index_set = index_set
        self.scope = scope or Scope.empty()
        self._binding = resolve_collection_binding(
            WireRef.from_index_set(index_set),
            binder=binder,
            binding=binding,
        )
        self.check_index_set()

    def check_index_set(self) -> None:
        """Refuse an ``IndexSet`` this backend could build but never use.

        Runs once, when the index is made, so a set that would leave every
        write a no-op fails there rather than in a search that finds nothing.
        """

    @property
    def physical(self) -> IndexSet[K, V, D, ID, META]:
        return self.index_set

    def _rescoped(self, scope: Scope) -> Self:
        """This index, bound to ``scope``: the same engine, class and settings.

        What a backend that can be scoped returns from ``clone_with_scope``.
        A copy rather than a constructor call, so a subclass stays itself
        whatever its ``__init__`` takes; unbound, so the scoped store it
        joins can bind it.
        """
        clone = copy.copy(self)
        clone.scope = scope
        clone._store = None
        return clone

    def _str_serde(self) -> SerDe[str, ID]:
        return self.index_set.str_serde

    def _blob_ops(self) -> BlobOps[ID]:
        return self.index_set.blob_ops

    @abstractmethod
    def wrap_data(self, data: D, extras: E) -> M:
        """Build KeyMap ``M`` from wired ``D`` plus envelope ``E``."""

    @abstractmethod
    def unwrap_data(self, record: M) -> D:
        """Extract wired ``D`` from KeyMap ``M`` (drops envelope fields)."""

    @abstractmethod
    def unwrap_envelope(self, record: M) -> E:
        """Extract envelope ``E`` from KeyMap ``M``."""

    def _physical_id_blob(self, key: K) -> ID:
        leaf = self.index_set.id_serde.serialize(key)
        return self._item_key_blob(leaf)

    def __repr__(self) -> str:
        from kvtsjl.store.repr_util import index_backend_repr

        return index_backend_repr(self)
