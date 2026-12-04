# Concepts

[← README](https://github.com/mashin-io/kvtsjl/blob/main/README.md)

kvtsjl has two kinds of keyed collection — stores and indexes — and builds both from the same three layers:

| | Store | Index |
|---|---|---|
| What your code holds | `KvStore[K, V]` | `Index[Q, K, V, M]` |
| Its schema: what, not where | `KvSet` | `IndexSet` |
| Its backend: where | `KvBackend` | `IndexBackend` |

How they fit: a store's backend is wrapped by a leaf store, while an index's backend *is* the index. Both backends hold a schema and a binding that turns keys and scopes into the medium's ids, and both stores and indexes are `KeyMap`s, so one algebra covers them.

```mermaid
classDiagram
    direction TB
    class KeyMap~K, T~ {
        get(key)
        set(key, value)
        delete(key)
    }
    class KvStore~K, V~ {
        scan()
        update()
        indexed()
        scoped()
    }
    class Index~Q, K, V, M~ {
        search(query)
        sync(key, value)
    }
    KeyMap <|-- KvStore
    KeyMap <|-- Index
    KvStore <|-- LeafKvStore
    LeafKvStore o-- KvBackend : backend
    Index <|-- IndexBackend
    KvBackend --|> PhysicalBackend
    IndexBackend --|> PhysicalBackend
    KvBackend --> KvSet : kvset
    IndexBackend --> IndexSet : index_set
    KvSet --|> PhysicalSchema
    IndexSet --|> PhysicalSchema
    PhysicalBackend --> CollectionBinding : binding
```

## A store

`KvStore[K, V]` is what your code holds: a typed map from keys `K` to values `V` with one set of operations on every backend.

| Operations | |
|---|---|
| `get`, `set`, `delete`, `exists`, `stat` and their `batch_` forms | point reads and writes; a batch is one request where the medium allows |
| `scan(where=, order_by=, after=, distinct_on=, limit=)`, `tally()` | listing, filtered and ordered — see [Queries and updates](queries-and-updates.md) |
| `update`, `batch_update`, `set_if_absent`, `get_or_set` | decide from what is stored, written only if unchanged |
| `set_stream`, `read_stream`, `get_to` | values larger than memory |
| `expired_keys`, `gc_expired` | expiry under your control |

Every combinator — `mirror`, `fallback_read`, `zip_with`, `indexed`, `scoped`, `map`, … — returns a `KvStore`, so a composition is used exactly like a single store. See [Composition](composition.md).

## An index

`Index[Q, K, V, M]` finds the keys of a store's values: `search` takes a query `Q` (a term, a `VectorQuery`, a `ChromaQuery`, your own) and returns keys `K`, and the index keeps metadata `M` per key. An index is a `KeyMap[K, M]` too: `get(key)` returns what it holds for a key — for a vector index, a `VectorRecord` with your metadata, the document and the embedding.

| Operations | |
|---|---|
| `store.search(index, query)`, or `store.via.<name>(query)` | the matching values, read back from the store |
| `store.search_hits(index, query)` | the keys, with what the index keeps (score, document, metadata) |
| `index.get(key)`, `index.set(key, record)` | the metadata it keeps for a key |

An index is attached to a store with `store.indexed(...)` or `store.indexed_as(bundle)` and kept in step by it: every write and delete updates it after the record is committed, and a scoped view of the store scopes it too. Kinds: exact key, term and vector. See [Indexes](indexes.md).

## A collection's schema: `KvSet`

A `KvSet` describes a collection; it holds no data. It names the collection and its version, and says how keys and values are stored:

```python
docs = KvSet.with_str_keys(
    "docs",                                   # name; with the version, the collection: docs:v1
    value_serde=SerDe.json_dataclass(Doc),    # value ⇄ stored form
    scope_schema=("tenant",),                 # the scope kinds a key lives under
    ttl_policy=TtlPolicy.hourly(),            # default expiry, if any
)
```

A `SerDe[T, BLOB]` converts between your type and what the medium stores. Keys are strings (or bytes) unless you pass a `key_serde`. For values:

- `SerDe.json_dataclass(Doc)` — a dataclass as JSON, nothing to install; field types are checked when it is made, so a value always reads back as written;
- `for_pydantic_bytes(Model)` (`kvtsjl[pydantic]`) — a Pydantic model;
- `SerDe.json_bytes()`, `SerDe.utf8_bytes()`, `SerDe.identity(bytes)` — JSON values, text, raw bytes;
- `SerDe.compressed("zstd", inner)` — compress any of them (`gzip` and `zlib` in core; `zstd`, `lz4` as extras);
- your own: `SerDe(serializer=…, deserializer=…, blob_type=bytes)`.

## An index's schema: `IndexSet`

An `IndexSet` is to an index what a `KvSet` is to a store: what it holds, independent of the engine.

```python
by_meaning = IndexSet.with_str_ids(
    "notes",                                         # name and version, as for a KvSet
    id_serde=SerDe.identity(str),                    # key ⇄ the engine's id
    meta_serde=SerDe.identity(dict),                 # the metadata it keeps ⇄ the engine's form
    embedding_of=lambda key, note: embed(note.text), # a value's vector
    document_of=lambda key, note: note.text,         # the text the vector came from
)
```

Also `scope_fields` (the metadata field that holds a scope, for engines that cannot filter on ids), `owned_fields` (the fields this view writes, when several share an entry), and `reuse_embedding` (on by default: a document whose text has not changed is not embedded again). The same `IndexSet` goes to any backend.

## Scopes

A scope is a set of named parts — `tenant=acme`, `user=alice` — that a key lives under. `store.scoped(tenant="acme")` is a view of one tenant: it reads and writes only that tenant's entries, through every store and index beneath it, and cannot express another tenant's key. `store.beneath()` addresses every scope beneath a view at once, each key carrying its scope, in one batch. Declare the kinds with `scope_schema` so a write that names too few of them is refused rather than stored somewhere ambiguous.

On each medium the scope becomes part of the key — `docs:v1:tenant:acme:q3` in Redis, a path on disk or in a bucket, columns in SQL — never a field kvtsjl adds to your value. In an index it becomes part of the entry's id (`user:alice:n1`), or goes in the metadata field you declared in `scope_fields`, and the search filters on it inside the engine.

## Backends

A `KvBackend` is the I/O for one storage medium, behind a store; an `IndexBackend` (or `VectorIndexBackend`) is the I/O for one search engine, behind an index. They share the same binding of keys and scopes to the medium, and each is what you write to support a new one ([Extending](extending.md)). Those included are listed in [Backends](backends.md) and [Indexes](indexes.md). The `Memory*` ones keep everything in RAM, for tests.

## `KeyMap`

`KeyMap[K, T]` is any keyed map with `get`, `set` and `delete`: a store, an index's per-key metadata, or a map of your own. The algebra — `zip_with`, `map`, `imap`, `then`, `expand`, `coalesce` — is defined on it, so it applies to all of them.

## Footprint-free

A write stores your value — and in an index, your document, its vector and the metadata you chose — with what the medium already keeps — a file's mtime, an object's `LastModified`, Redis's `EX`. kvtsjl adds no metadata keys, object tags or sidecar files unless you opt in when you build the store (a TTL mode that uses a standard header or platform field, or a sidecar you ask for). Any other client reads your data as is, and replacing kvtsjl leaves nothing to explain.

## Errors that say what happened

- `UncommittedWriteError` — the write or delete failed at or before its commit point; the record is as it was.
- `PartialSyncError` — the write or delete took; a part, copy or index after its commit point is stale.
- `KvStoreConflict` — `update` lost every attempt to concurrent writers and wrote nothing.
- `KvStoreUnsupported` — the medium cannot do what was asked (an atomic replace on a filesystem, a query under `Pushdown.STRICT` that would run in process). Never logged away, under any sync policy.
- `KvStoreScopeError` — a key outside the view's scope, or naming too few of its kinds.
