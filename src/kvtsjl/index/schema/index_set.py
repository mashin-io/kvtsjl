"""Index wire identity: id + domain metadata SerDe and optional projections."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from kvtsjl.schema.blob_ops import BlobOps, StrBlobOps
from kvtsjl.schema.physical import PhysicalSchema
from kvtsjl.serde import SerDe


@dataclass(frozen=True, slots=True)
class IndexSet[K, V, D, ID, META](PhysicalSchema[K, D, ID, META]):
    """Wire descriptor for a leaf index backend over values ``V``.

    Serdes round-trip domain meta ``D`` only. KeyMap ``M`` on ``IndexBackend`` is
    composed over ``D`` at the physical boundary (search-only fields stay off-wire).
    ``V`` is the value of the store the index is attached to: the type its
    hooks read, and what ties a hook to the store it indexes.
    """

    str_serde: SerDe[str, ID]
    blob_ops: BlobOps[ID]
    embedding_of: Callable[[K, V], Sequence[float] | None] | None = None
    """A value's vector; ``None`` when it has none."""
    document_of: Callable[[K, V], str | None] | None = None
    """The text a value's vector came from. A view without it owns no entries."""
    scope_fields: Mapping[str, str] | None = None
    """Scope kind -> the caller's own metadata field, for engines that filter
    only on payload. kvtsjl fills a field you declared and named; it never
    invents one. Leave unset where the backend can filter on the id prefix.
    """
    owned_fields: Sequence[str] | None = None
    """Metadata fields this view writes, for a view that owns part of an entry.

    Deleting from such a view clears these and leaves the entry; without them
    kvtsjl cannot tell which fields are yours, and will not guess.
    """
    reuse_embedding: bool = True
    """Keep the stored embedding when the document has not changed.

    Embedding is the expensive part of a sync and usually a network call, so
    re-running it for a write that did not touch the document is wasted. Set
    ``False`` where the vector depends on something other than the document —
    a model change, or metadata folded into the vector — and every sync should
    re-embed.
    """

    @property
    def id_serde(self) -> SerDe[K, ID]:
        return self.key_serde

    @property
    def meta_serde(self) -> SerDe[D, META]:
        return self.data_serde

    @classmethod
    def create(
        cls,
        name: str,
        *,
        version: int | str = 1,
        id_serde: SerDe[K, ID],
        meta_serde: SerDe[D, META],
        str_serde: SerDe[str, ID],
        blob_ops: BlobOps[ID],
        embedding_of: Callable[[K, V], Sequence[float] | None] | None = None,
        document_of: Callable[[K, V], str | None] | None = None,
        reuse_embedding: bool = True,
        scope_fields: Mapping[str, str] | None = None,
        owned_fields: Sequence[str] | None = None,
    ) -> IndexSet[K, V, D, ID, META]:
        return cls(
            name=name,
            version=version,
            key_serde=id_serde,
            data_serde=meta_serde,
            str_serde=str_serde,
            blob_ops=blob_ops,
            embedding_of=embedding_of,
            document_of=document_of,
            reuse_embedding=reuse_embedding,
            scope_fields=scope_fields,
            owned_fields=owned_fields,
        )

    @staticmethod
    def with_str_ids[KK, VV, DD, META_T](
        name: str,
        *,
        version: int | str = 1,
        id_serde: SerDe[KK, str],
        meta_serde: SerDe[DD, META_T],
        embedding_of: Callable[[KK, VV], Sequence[float] | None] | None = None,
        document_of: Callable[[KK, VV], str | None] | None = None,
        reuse_embedding: bool = True,
        scope_fields: Mapping[str, str] | None = None,
        owned_fields: Sequence[str] | None = None,
    ) -> IndexSet[KK, VV, DD, str, META_T]:
        return IndexSet(
            name=name,
            version=version,
            key_serde=id_serde,
            data_serde=meta_serde,
            str_serde=SerDe.safe_str(),
            blob_ops=StrBlobOps(),
            embedding_of=embedding_of,
            document_of=document_of,
            reuse_embedding=reuse_embedding,
            scope_fields=scope_fields,
            owned_fields=owned_fields,
        )

    def same_schema_as(self, other: IndexSet[K, V, D, ID, META]) -> bool:
        return (
            self.same_physical_as(other)
            and self.str_serde is other.str_serde
            and self.blob_ops is other.blob_ops
            and self.embedding_of is other.embedding_of
            and self.document_of is other.document_of
        )
