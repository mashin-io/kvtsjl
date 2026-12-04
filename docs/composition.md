# Composition

[← README](https://github.com/mashin-io/kvtsjl/blob/main/README.md)

Every combinator takes stores and returns a store, so they nest freely and every operation works through all of them. This page covers the combinators, records kept across several stores, the laws every composition obeys, and how copies start their life.

---

## Chaining stores

Build behavior by **chaining methods on a store** — no subclassing, no wrapper boilerplate. Each method returns a new store.

| Method | Effect |
|--------|--------|
| `.indexed(index, …)` | Attach indexes; writes sync to all; enables `search` / `search_hits` |
| `.fallback_read(other)` | Read `other` where this store misses; a hit is copied forward without replacing anything; `.fill_missing()` copies all this store lacks. On a plain `KeyMap` it is `.coalesce(other)` |
| `.mirror(secondary)` | Write-through to secondary; reads stay on primary |
| `.readonly()` | Reject mutations |
| `.scoped(tenant_id=…)` | Narrow to a logical key prefix / namespace |

```python
from kvtsjl.backends.redis import RedisKvStore
from kvtsjl.backends.s3 import S3KvStore

redis_store = RedisKvStore.flat(kvset, redis_client)                  # hot tier
s3_archive = S3KvStore(kvset, client=s3_client, bucket="archive")      # cold fallback
s3_audit = S3KvStore(kvset, client=s3_client, bucket="audit")          # write-through replica

# Chain: tiered reads → audit mirror → indexes, then one tenant's view of all of it
store = (
    redis_store
    .fallback_read(s3_archive)
    .mirror(s3_audit)
    .indexed(vector_index, term_index)
    .scoped(tenant_id="acme")
)

store.set("doc:1", document)          # writes Redis, then the S3 audit copy, then the indexes
hits = store.search_hits(store.indexes[0], VectorQuery(content="quarterly report"))
readonly_view = store.readonly()      # same data, no mutations
```

`.scoped()` comes last: it scopes every store beneath it, so the archive, the audit copy and the indexes are all the tenant's. Scoping only `redis_store` would read and write the other stores unscoped. A scoped indexed store searches through its own scoped indexes — `store.indexes`, or by name with `indexed_as(bundle)` and `store.via` (see [Indexes](indexes.md)).

The wrapper types (`IndexedKvStore`, `MirrorKvStore`, …) exist for typing and introspection; build stores with the methods above.

---

## Store algebra

`KeyMap[K, T]` (and every `KvStore`) is an **abstract data type** over keys and values. Algebra acts on values, keys, and across maps.

| Axis | Operator | Role |
|------|----------|------|
| Values | `.map` / `.imap` | View / invertible codec |
| Values | `.zip` / `.zip_with` / `.zip_as` | Pointwise product; parts are `T \| None` |
| Values | `.expand` / `.expand_map` | Value → nested collection; **same outer `K`**; caller folds |
| Keys | `.imap_keys` | Caller ↔ storage key (e.g. hash) |
| Keys | `.scoped` | Restrict keyspace |
| Keys | `.scope_from` | Take only some kinds of the scope given (a part keyed more coarsely than its record) |
| Keys | `.beneath` | Every scope beneath this one, each key carrying its scope (`Scoped[K]`) |
| Across | `.then` / `.then_with` | `other[self[k]]` / `other[f(k,v)]` (FK-style) |
| Merge | `.fallback_read` (`.coalesce` on a `KeyMap`) | Left-biased: this store's value, else the other's |
| Policy | `.mirror`, `.indexed`, `.readonly` | Operational |

### Optional zip

A row exists if **any** part is present (or, with `mandatory=[…]`, every mandatory one); each field is independently `PartV | None`. `set` writes non-`None` parts and *unsets* `None` ones: each part removes only what is its own, so a column-group view of a table its siblings share (`shares_table=True`) nulls just the columns it writes and leaves the row. `delete` removes the record: mark the view the record is committed through `owns_rows=True`, since on a shared table only that view creates and deletes rows — a sibling view only updates rows that exist, so declare sibling views `after_commit` (kvtsjl refuses them anywhere else), and deleting through one removes only its columns. `scan` lists exactly the keys `get` returns.

```python
from dataclasses import dataclass

from kvtsjl import KeyMap

@dataclass
class Article:
    meta: dict | None
    body: str | None

articles = KeyMap.zip_with(Article, meta=meta_store, body=body_store)
# or: KvStore.zip_with(...) — same API on stores

articles.set("doc:1", Article(meta={"tag": "news"}, body="…"))
articles.set("doc:1", Article(meta=None, body="updated"))  # clears meta, keeps body
```

**A part that decides existence** — when one part refers to the others (a row pointing at a body), name it `commit_part`. It is written last and removed first, so a reader that finds it always finds what it refers to; it alone answers `exists` and `scan`; and `set_if_absent` commits the record once:

```python
records = KvStore.zip_with(Record, commit_part="row", row=rows, body=bodies)
records.set_if_absent("doc:1", Record(row=row, body=body))  # True once, then False
```

**Child rows as a part** — a parent that owns a set of rows, each keyed under the parent, reads and writes them as one value with `group_by`. They refer to the record, so declare them `after_commit`: written only once the commit part has (never by a `set_if_absent` that loses), removed with the record, and never deciding whether it exists:

```python
turns = KvStore.zip_with(
    Turn, commit_part="core", after_commit=("mounts",),
    core=turn_rows, body=bodies,
    mounts=mount_rows.group_by("consumer_turn_id")    # Mapping[card_turn_id, Mount]
                     .scope_from("user"),              # receipts are keyed by user, not session
)
turns.set("t1", Turn(core=…, body=…, mounts={"c1": m1, "c2": m2}))  # c3, if stored, is removed
turns.get("t1").mounts                                               # {} when there are none
```

**Changing one part of an existing record** is an `update` of the record. It writes only if the commit part is unchanged — a record that is absent, or deleted meanwhile, is written nowhere — and only the parts that changed are written. Part names stay typed:

```python
turns.update("t1", lambda t: Put(replace(t, feedback=fb)) if t is not None else Keep())  # None if absent
turns.update("t1", lambda t: Put(replace(t, mounts={"c3": m3})) if t else Keep())     # replaces the children
```

A part before the commit point (a body) cannot be changed this way — it would be rewritten before the record is known to be unchanged — so declare the parts you update `after_commit`. A part on the commit part's own row (a column group) is written only where the row is; in your transaction (see below) the update commits or rolls back as one.

**Strict typing** — prefer `.zip_as` with a parts bundle (like `.indexed_as` for indexes):

```python
from kvtsjl.keymap_algebra import ZipPartsBundle

@dataclass
class ArticleParts(ZipPartsBundle[str]):   # names the key type
    meta: KvStore[str, dict]
    body: KvStore[str, str]

articles = KvStore.zip_as(Article, ArticleParts(meta=meta_store, body=body_store))
# KvStore[str, Article] with per-part value types on the bundle
```

Or keep `.zip_with` and annotate a `TypedDict` at the call site:

```python
from typing import TypedDict

class ArticlePartsTD(TypedDict):
    meta: KvStore[str, dict]
    body: KvStore[str, str]

parts: ArticlePartsTD = {"meta": meta_store, "body": body_store}
articles = KvStore.zip_with(Article, **parts)
```

Compose each part first, then zip:

```python
articles = (
    KvStore.zip_with(
        Article,
        meta=redis.scoped(part="meta").fallback_read(s3_legacy.scoped(part="meta")),
        body=s3.scoped(tenant_id="acme", part="body"),
    )
    .indexed(vector_index, term_index)
)
```

```mermaid
flowchart LR
  subgraph parts [Part stores — each already composed]
    Meta["meta: .scoped → .fallback_read()"]
    Body["body: S3 .scoped"]
  end

  Zip[".zip_with(Article, …)"]
  Idx[".indexed()"]

  Meta --> Zip
  Body --> Zip
  Zip --> Idx
```

### `then` / `then_with`

Foreign-key style lookup. Reads only: the view has no `set`.

```python
order_users = orders.then(users)  # OrderId → User
docs_authors = docs.then_with(lambda k, d: d.author_id, authors)  # DocId → Author
```

### `expand` / `expand_map`

Keep outer keys; put multi-results **inside** the value as a nested collection. No global keyspace explosion—caller folds with `.map` or `.expand_map`.

```python
# UserId → KeyMap[Email, bool] (or another Col shape)
per_user_emails = users.expand(lambda user_id, user: email_index.children_of(user_id))

# Fold nested Col → aggregated value
address_book = per_user_emails.map(lambda col: sorted(col.keys()))

summaries = users.expand_map(
    lambda k, u: email_index.children_of(k),
    lambda k, u, col: UserSummary(u, emails=list(col.keys())),
)
```

### `imap_keys`

Map caller keys to storage keys (e.g. SHA-256). One-way maps cannot `scan` without an inverse.

```python
hashed = memory.imap_keys(sha256_hex, from_store)  # from_store optional
```

### `beneath`: many scopes, one batch

A scoped view addresses one scope. `beneath()` addresses every scope beneath it at once: each key is a `Scoped(scope, key)` whose `scope` names the kinds the view has not fixed — all of them:

```python
mine = bodies.scoped(user=u).beneath()                       # KvStore[Scoped[Hash], bytes]
found = mine.batch_get([Scoped(Scope.of(slug=s), h) for s, h in refs])
for ref in mine.scan(): ...                                  # ref.scope, ref.key
```

- **Isolation holds by construction.** A view scoped to `user=u` cannot express a key under another user: a key naming a fixed kind, missing one, or naming an unknown one raises `KvStoreScopeError`.
- **It is a store.** Every operation works through it — `get`, `set`, `delete`, `update`, every batch form, scans and expiry — and it composes like any other.
- **A batch is one batch across scopes**, split by the medium's limits: one SQL query over (scope, key) rows, one Redis `MGET`, and on object stores one concurrent batch under the store's `io_concurrency` — those media have no multi-object read.
- **Compositions are rebuilt over their children's `beneath()`**: `cache.fallback_read(durable, copy_clock=CopyClock.COPY).scoped(user=u).beneath()` reads the cache in one batch, the misses from the durable store in one batch, and fills in one batch. `mirror`, `zip_with`, `imap` and `imap_keys` are rebuilt too; any other store is correct through `beneath()` with one batch per scope.

`beneath()` and `scoped()` commute: `v.beneath().scoped(slug=s)` and `v.scoped(slug=s).beneath()` address the same entries, and on a view with nothing left beneath every key's scope is empty. A scan through `beneath()` needs the scope recoverable from what is listed — a declared `scope_schema`, and the scope in the key or (SQL) in its columns — and refuses otherwise, before any row; keyed operations still work there. `scan_scoped()` is `beneath().scan()` with each entry's whole scope.

---

## Composition laws

The store algebra above builds stores from stores. A second, smaller algebra governs it: one set of rules for how **every** composition that puts a record in more than one place — `mirror`, `fallback_read`, `indexed`, `zip_with`, and any you write — carries out **every** operation.

A composition declares only what each place is to the record. That is its **role**:

| Role | Example | Written | Removed | Read |
|------|---------|---------|---------|------|
| **Component** | a zip's body | before the authority | after it | assembled into the record |
| **Authority** | mirror's primary, a zip's `commit_part` | the commit point | first | decides existence |
| **Dependent** | mirror's secondary, indexes, a cache | after the authority | after it | per its *lookup* |
| **Fallback** | `fallback_read`'s secondary | never | never | after the authority misses |

A target has exactly one role — a component is written before the commit point and the authority *is* it, so the two never merge. But role is independent of **shape**: whether a target holds the whole record or a piece of it. A piece that decides existence is the authority holding a piece — a zip's `commit_part`. When several pieces must *all* be present, there is no authority: every piece is a component and `mandatory=[…]` decides, at the cost of `set_if_absent`.

Plus, per target: its **lookup** (read before the authority — a cache; after it — a fallback; or never — an index), whether a read **fills** it on a miss (promotion, read-through caching), and for a dependent its **sync policy**.

From that declaration come the only orders any operation uses:

- **Commit** — components → authority → dependents (`set`, `batch_set`, `set_if_absent`, `update`, `set_stream`)
- **Removal** — authority → components → dependents (`delete`, `batch_delete`, `delete_where`, an `update` that removes, GC)
- **Lookup** — caches → authority → fallbacks (`get`, `exists`, `stat`, `read_stream`)
- **Assembly** — authority, then the other parts (records split across a zip)

One `set` and one `delete` through `KvStore.zip_with(Artifact, commit_part="about", about=…, content=…).mirror(replica).indexed(index)`, and what a failure at each step raises:

```mermaid
sequenceDiagram
    participant you as your code
    participant content as content · component
    participant about as about · authority
    participant replica as replica · dependent
    participant index as index · dependent

    Note over you,index: set: components, the authority, then dependents
    you->>content: set
    Note right of content: fails: UncommittedWriteError
    you->>about: set, the commit point
    Note right of about: fails: UncommittedWriteError
    you->>replica: set
    Note right of replica: fails: PartialSyncError, the rest skipped
    you->>index: upsert
    Note right of index: fails: PartialSyncError

    Note over you,index: delete: the authority, components, then dependents
    you->>about: delete, the record is gone
    Note right of about: fails: UncommittedWriteError, nothing removed
    you->>content: delete
    Note right of content: fails: PartialSyncError
    you->>replica: delete
    Note right of replica: fails: PartialSyncError
    you->>index: delete
    Note right of index: fails: PartialSyncError
```

Each operation is one of those traversals plus when it stops, how it combines results, and what a failure means. So these hold for every composition, at every level of nesting:

1. **Commit before derive** — no dependent is written before the record is committed.
2. **Referent before reference** — parts are written before the authority that refers to them, and removed after it.
3. **A part is unset, a record is deleted** — writing a part as absent removes only that part's own data (a shared-table view nulls its own columns); deleting the record removes it all. Every view of a shared entry, table row or index entry, follows one rule: only the view that owns entries creates or deletes them.
4. **Existence is a read** — `exists(k)` holds exactly when `get(k)` returns a record.
5. **Scans list only records** — every key a scan yields is one `get` returns.
6. **Reads write only fills, and a fill never replaces** — a promotion is a conditional write, so a value written since the miss is kept. A copy keeps the record's write clock, and so its remaining life, unless the target says its TTL counts from the copy (`copy_clock=CopyClock.COPY`, a cache).
7. **Values flow downstream only** — fallback → authority → copies; a stale cache or a lagging replica is never written back.
8. **Failures say which side of the commit they fell on** — `UncommittedWriteError` (`committed=False`): the change did not take and the record is as it was; `PartialSyncError` (`committed=True`): it took, and a part or dependent is stale. A delete's commit point is the authority's removal, so a delete that fails there removes nothing.
9. **Unsupported is never best-effort** — a `KvStoreUnsupported` (asking a medium for something it cannot do) is raised under every sync policy, never logged away.
10. **Budgets don't couple targets** — GC gives each target the full budget.
11. **After-commit work waits for your commit** — over a store in your transaction, index and copy syncs, and the removal of a deleted record's body, queue until `flush_index_syncs()` (or `discard_index_syncs()` on rollback).
12. **Composition is closed** — a composition is a target to its parent, and the laws hold for the parent whatever the child is.

Writing your own composition means declaring roles — no ordering code:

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

### Writing a record in your transaction

kvtsjl never begins or commits your transaction; it only keeps the record's order inside it. With an adapter whose first write opens the transaction, a record's body (written before the commit point) uploads before `BEGIN`, the row and every part on the same connection join one transaction, and parts on other media wait for your commit:

```python
adapter = SqliteSqlDbClientAdapter(conn, autocommit=False, begin_on_write=True)
try:
    turns.set(turn_id, turn)        # body first, then BEGIN at the row
    conn.commit()
    turns.flush_index_syncs()       # copies and indexes on other media
except Exception:
    conn.rollback()
    turns.discard_index_syncs()
    raise
```

A part failing inside the transaction raises `UncommittedWriteError` — roll back and the record is as it was; the uploaded body is left for GC. Work that must happen atomically with a delete is yours to put in the same transaction — kvtsjl runs no callbacks of yours. Open the transaction, read what you need, do your work, delete, commit. For expiry, `expired_keys` names the records; they no longer read back as records, so read the parts your work needs from their own stores, then `batch_delete`. A record's body is removed only once you commit.

---

### A cache, or a new version: when a copy starts its life

`fallback_read` promotes what it finds in the fallback. What the promoted copy's TTL counts from depends on what the store in front is for, so say it:

```python
new_version.fallback_read(old_version)                              # copies keep each record's remaining life
local_cache.fallback_read(durable, copy_clock=CopyClock.COPY)       # copies stay for the cache's TTL from now
```

A promote writes into the store in front, so that store must not write to the fallback it reads from. `cache.mirror(durable).fallback_read(durable)` would promote through the mirror and rewrite `durable` with every value it had just read; built with `promote=True`, it raises `KvStoreComposeError`. Read through a cache with `cache.fallback_read(durable)`, and write through it with `durable.mirror(cache)`.

The default, `CopyClock.RECORD`, carries each record's write clock: a record written three days ago into a store with a four-day TTL has one day left. `CopyClock.COPY` makes the TTL mean how long to keep a copy — with `RECORD`, a cache with a one-day TTL would receive every record older than a day already expired, and never serve it. Every copy follows the choice — read fills, streamed fills and `fill_missing` — and under `COPY` the fallback is not asked for a clock at all.

### Filling a store from its fallback

A fallback already says where the records a store lacks can be found, so copying them over is an operation of that composition — the same lookup, run over keys:

```python
filling = records.fallback_read(live_turns)

list(filling.missing_keys())        # what live_turns holds and records lacks
stats = filling.fill_missing(limit=500)
# FillStats(scanned=…, missing=…, written=…, lost_race=…, source_miss=…)
```

Each copy is a conditional write of the whole record — components, then the authority, then its indexes and copies — so nothing `records` holds is ever replaced; a writer that got there first is counted in `lost_race`. It works at any depth: ask `records.fallback_read(src).indexed(index)` and the fallback inside is found and the copies are indexed; `imap` and `imap_keys` views translate what the store behind them lacks. The fallback's write clock is carried unless the composition says `copy_clock=CopyClock.COPY`, keys are read a page at a time, and a later call continues where a `limit` stopped. Every medium supports the conditional insert in one request (the table above).
