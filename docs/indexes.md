# Indexes

[← README](https://github.com/mashin-io/kvtsjl/blob/main/README.md)

An index is derived from a store: attach it with `.indexed(...)` or `.indexed_as(bundle)` and every write, update and delete through the store keeps it in step, after the record is committed. A search returns keys and per-key metadata (`search_hits`) or the records themselves, read back from the store (`search`).

An index has the same two halves as a store: an `IndexSet` says what it holds — ids, the metadata it keeps, how a value becomes a vector and a document — and an `IndexBackend` is the engine it lives in (see [Concepts](concepts.md#an-indexs-schema-indexset)). The same `IndexSet` goes to any backend.

`MemoryKeyIndex`, `MemoryTermIndex` and `MemoryVectorIndex` keep everything in RAM: test doubles, and nothing survives a restart. `ChromaVectorIndex` keeps vectors in ChromaDB; it does not yet support a scoped view, and `.scoped()` on a store indexed by it raises `KvStoreScopeError`. Implement `IndexBackend` or `VectorIndexBackend` for another search engine (see [Extending](extending.md)).

A write reaches an index after the record is committed; a search finds keys in the index's engine and reads the values back from the store:

```mermaid
sequenceDiagram
    participant you as your code
    participant store as indexed store
    participant below as the store beneath
    participant index as index
    participant engine as engine

    Note over you,engine: a write
    you->>store: set(key, value)
    store->>below: set(key, value), the record is committed
    store->>index: sync(key, value)
    index->>engine: get(key), what it holds now
    index->>index: meta_of: merge_data, document_of,<br/>embedding_of only if the document changed
    index->>engine: upsert(key, value, meta)

    Note over you,engine: a search
    you->>store: search(index, query)
    store->>index: search(query, limit)
    index->>engine: the nearest keys inside the view's scope
    engine-->>index: keys, in rank order
    index-->>store: hits: each key with its score, document and metadata
    Note over you,index: search_hits(index, query) returns the hits here
    store->>below: batch_get(keys)
    store-->>you: the values, in rank order
```

## Indexed search

Attach indexes with `.indexed(...)`. Mutations on the store sync every attached index.

```python
from kvtsjl import KvSet, MemoryKeyIndex, MemoryKvStore, MemoryTermIndex, SerDe

kvset = KvSet.with_str_keys("docs", key_serde=SerDe.identity(str), value_serde=SerDe.utf8_bytes())
terms = MemoryTermIndex(terms_of=lambda k, v: v.split())
store = MemoryKvStore(kvset).indexed(
    MemoryKeyIndex(),  # exact key lookup
    terms,             # term → keys
)

store.set("doc:1", "hello world")
store.set("doc:2", "hello again")

assert store.search(terms, "hello")  # hydrated values
hits = store.search_hits(terms, "world")
```

An index holds what is written through the store it is attached to, so where it sits in a composition decides what it sees. A `fallback_read`, a `mirror` or a `readonly` view kept over an indexed store searches as that store does — `search`, `search_hits`, `indexes` and `.via`, typed the same, values read through the view, and still so when scoped or wrapped again:

```python
store = primary.indexed_as(find).fallback_read(legacy)   # a migration
store.get("q2")                    # found in legacy, promoted through the index
store.via.words("legacy")          # so it is found
```

That is the order for a migration: a promotion is a write into the indexed store, so it is indexed. With the index above the fallback instead — `primary.fallback_read(legacy).indexed_as(find)` — a record only the fallback holds is readable but not searched, as it is not scanned, and a promotion does not index it: reads write only the fill. Either way, [`fill_missing`](composition.md#filling-a-store-from-its-fallback) copies every record the fallback holds through the composition, indexes included.

---

## Vector search

Vector indexes carry wired metadata (`VectorRecord`) plus optional document, embedding, and search-time **score**.

```python
from kvtsjl import IndexSet, KvSet, MemoryKvStore, MemoryVectorIndex, SerDe, VectorQuery

def embedding_of(_key: str, value: str) -> list[float]:
    return [float(len(value)), float(value.count(" "))]

kvset = KvSet.with_str_keys("docs", key_serde=SerDe.identity(str), value_serde=SerDe.utf8_bytes())
index_set = IndexSet.with_str_ids(
    "docs",
    id_serde=SerDe.identity(str),
    meta_serde=SerDe.identity(dict),
    embedding_of=embedding_of,
    document_of=lambda _k, v: v,
)
vec = MemoryVectorIndex(
    index_set=index_set,
    merge_data_fn=lambda _k, _v, prev: {"score": 0.0} if prev is None else prev,
    embed_content=lambda text: embedding_of("", text),
)

store = MemoryKvStore(kvset).indexed(vec)
store.set("a", "short")
store.set("b", "much longer text")

# By embedding or by embeddable content (text, bytes, …)
results = store.search(vec, VectorQuery(content="longer"))
hits = store.search_hits(vec, VectorQuery(embedding=[16.0, 1.0]))
```

**ChromaDB** (optional extra): pass your own `Collection`; kvtsjl handles upsert, metadata round-trip, and `ChromaQuery` filters.

```python
import chromadb
from kvtsjl.backends.index.chroma import ChromaQuery, ChromaVectorIndex

collection = chromadb.EphemeralClient().get_or_create_collection("my-docs")
chroma = ChromaVectorIndex(index_set=index_set, collection=collection, merge_data_fn=...)
store = MemoryKvStore(kvset).indexed(chroma)
hits = store.search_hits(chroma, ChromaQuery(embedding=[1.0, 0.0], where={"tag": "news"}))
```

---

## Indexes under a scope

A scoped view of an indexed store scopes its indexes too: a search through one tenant's or user's view never returns another's entries. Each index backend has to support it (see [Extending](extending.md#a-search-engine)); the in-RAM ones do, `ChromaVectorIndex` does not yet. The view holds its own scoped copies of the indexes, so search through those — by name, with a bundle:

```python
@dataclass
class Recall:
    words: MemoryTermIndex
    meaning: MemoryVectorIndex

notebook = store.indexed_as(Recall(words=..., meaning=...))
alice = notebook.scoped(user="alice")
alice.search(alice.via.meaning, VectorQuery(content="dark theme"))
```

`store.indexes` lists them in order when they were attached with `.indexed(...)`. A scoped view is searched with the index you attached — `alice.search(words, "dark")` — and answers from that view's scope alone; `alice.indexes` holds the view's own copies. An index that was never attached raises `KvStoreIndexError` ("not attached to this store").

## What a vector index needs

`IndexSet` says how a record becomes an index entry:

- `embedding_of(key, value)` — the vector, or pass `embedding` on the entry's metadata;
- `document_of(key, value)` — the text stored with it. A view with it creates entries; a view without it only writes its `owned_fields` into entries another view created, and one that declares neither is refused when it is made, since every write to it would be skipped;
- `merge_data_fn(key, value, previous)` (on the index) — the metadata kept with each entry, given what was there before;
- `embed_content` (on the index) — how a query's `content` becomes a vector, for `VectorQuery(content=...)`.
