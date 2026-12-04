# Extending

[← README](https://github.com/mashin-io/kvtsjl/blob/main/README.md)

kvtsjl ships backends for memory, the filesystem, Redis, S3, GCS, Azure Blob and SQL (SQLite), and a vector index for ChromaDB. None of them is special: each is a backend behind the same store, and a backend of your own gets everything they do.

| To support | Implement | You provide |
|---|---|---|
| a storage medium | `KvBackend` | the medium's reads and writes, given a `KvSet` |
| a search engine | `IndexBackend` or `VectorIndexBackend` | `get`, `set`, `delete`, `search`, `upsert` (and `merge_data` for a vector index), given an `IndexSet` |
| a value or key format | `SerDe` (or `StreamingSerDe` to stream) | to and from the stored form |
| a key layout | `NamespaceBinder` | how keys and scopes map to collections and prefixes |
| a composition | `StoreTopologyMixin` | the role each store plays (see below) |
| another SQL database | `SqlDbClientAdapter` | the statements, on your driver |

Your code depends on `KvStore` and `Index`, never on a medium's types, so adding or swapping a backend leaves compositions, indexes and call sites as they are.

## A storage backend

A `KvBackend` implements five methods, and a store over it has the whole algebra — composition, scopes, indexes, and scans with filters, order and grouping:

| Method | Does |
|---|---|
| `get(key)` | the value, or `None` |
| `set(key, value, *, ttl, created_at)` | store it, with the TTL the medium can honor |
| `delete(key)` | remove it; whether it was there |
| `scan_entries(query)` | the entries under the query's prefix and scope |
| `clone_with_scope(scope)` | the same backend, narrowed to a scope |

Two more give it atomic `update`, `set_if_absent` and everything built on them: `batch_read_versioned(keys)`, the values with a token for exactly what is stored, and `batch_write_if_unchanged(changes)`, which writes each change only where the entry is still what was read. A medium that cannot do that atomically leaves them out, and `update` refuses there rather than reading and then writing.

Two more stream values larger than memory: `set_stream` and `read_stream`.

Batch forms (`batch_get`, `batch_set`, `batch_delete`, …) default to loops over the point operations; override them where the medium has a native bulk call. `MemoryKvBackend` (`kvtsjl.backends.memory`) is the smallest complete implementation to read.

Wrap a backend in a store with `LeafKvStore(MyBackend(kvset, ...))` (`from kvtsjl.store.leaf import LeafKvStore`), or subclass `LeafKvStore` as the shipped stores do.

## A search engine

An index has the same two halves as a store. The `IndexSet` says what it holds — the ids, the metadata it keeps (`meta_serde`), how a value becomes a vector and the document it came from (`embedding_of`, `document_of`) — and the `IndexBackend` is the engine. A `VectorIndexBackend` implements `get`, `set`, `delete`, `search`, `upsert` and `merge_data`; attached with `store.indexed(...)`, it is kept in step with every write and delete.

To be usable under a scope, it overrides `clone_with_scope` and searches only that scope, *inside* the engine's search: dropping other scopes' hits from a global top-k would return a few of the best results instead of the best few. An engine that can filter on the id returns `True` from `supports_id_prefix_filter()` and filters on `scope_id_prefix()`; one that filters only on metadata uses the field the caller declares in `IndexSet.scope_fields`, the way a SQL view declares its scope columns. kvtsjl writes no field of its own. Call `assert_scoped_search_supported()` at the top of `search` so a backend that can do neither refuses instead of returning a trimmed top-k. `MemoryVectorIndex` (`kvtsjl.backends.index.memory_vector`) is the reference.

## A composition

A composition that puts a record in more than one place declares the role each place plays, and inherits the order of every operation from the [composition laws](composition.md#composition-laws). There is no ordering code to write:

```python
from kvtsjl.keymap_algebra.topology import Lookup, Role, Topology
from kvtsjl.store.compose.delegating import DelegatingKvStore
from kvtsjl.store.compose.topology import StoreTopologyMixin

class WriteThroughCache[K, V](StoreTopologyMixin[K, V], DelegatingKvStore[K, V]):
    def __init__(self, store: KvStore[K, V], cache: KvStore[K, V]) -> None:
        super().__init__(store)
        self._store, self._cache = store, cache

    def topology(self) -> Topology[K, V]:
        return Topology((
            self._target("store", Role.AUTHORITY, self._store),
            self._target("cache", Role.DEPENDENT, self._cache,
                         lookup=Lookup.BEFORE_AUTHORITY, fill=True),
        ))
```

Writes, conditional writes, deletes, cache-first reads that fill on a miss, existence, scans, GC and deferred syncs all follow. The full reference — every operation, the laws and the model's limits — is the docstring of `kvtsjl.keymap_algebra.topology`.

## A SQL database

`SqlDbKvStore` speaks to the database through a `SqlDbClientAdapter`; SQLite's (`SqliteSqlDbClientAdapter`) is included. An adapter receives each query as one request object — `select(SqlSelect)` carries the filters, the order, the keyset page and liveness — so new kinds of query reach an adapter without changing its signature. It reports what it can run (`supports_select`, `supports_distinct_on`, `supports_tally`, …); what it cannot is run in process, and `Pushdown.STRICT` refuses it. Conditional writes go through `insert_each_if_absent`, `replace_each_if` and `delete_each_if`, each reporting per row.
