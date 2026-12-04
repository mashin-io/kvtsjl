<p align="center">
  <img src="https://raw.githubusercontent.com/mashin-io/kvtsjl/main/docs/kvtsjl-logo.jpeg" alt="kvtsjl" width="420">
</p>

<p align="center">
  <a href="https://pypi.org/project/kvtsjl/"><img src="https://img.shields.io/pypi/v/kvtsjl" alt="PyPI"></a>
  <a href="https://pypi.org/project/kvtsjl/"><img src="https://img.shields.io/pypi/pyversions/kvtsjl" alt="Python"></a>
  <a href="https://github.com/mashin-io/kvtsjl/actions/workflows/ci.yml"><img src="https://github.com/mashin-io/kvtsjl/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/mashin-io/kvtsjl/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/kvtsjl" alt="License"></a>
</p>

**kvtsjl** is a typed, composable algebra of stores and indexes for Python. Combine any storage backends into caches, replicas, split records and scoped views; attach exact, term and vector indexes that every write keeps in step and every scope narrows. Updates are atomic on each backend, queries and searches run in the medium where it can, and nothing of kvtsjl's own is written to your data. It ships with Redis, S3, GCS, Azure Blob, SQL and filesystem stores and a Chroma vector index — or bring your own backend, for a store or an index, and inherit the whole algebra.

**Status:** alpha (0.1) · synchronous API · Python 3.12+ · no required dependencies · Apache-2.0

[Install](#install) · [In a minute](#in-a-minute) · [The idea](#the-idea) · [What you can build](#what-you-can-build) · [How it works](#how-it-works) · [Backends](#backends) · [Compared with](#compared-with) · [Docs](#documentation)

*kvtsjl* is read *kv-tasjīl*, from the Arabic *tasjīl* (تسجيل), "recording".

## Install

```bash
pip install kvtsjl                 # memory, filesystem, SQLite: no dependencies
pip install 'kvtsjl[redis,s3]'     # add the backends you use (see Backends)
```

## In a minute

A typed store, replicated, indexed by its words, isolated per tenant, updated atomically, searched, and queried by its values. It runs as is. The `Memory*` classes keep everything in RAM and stand in for real backends, as they do in tests; the same lines run over Redis, S3, GCS, Azure Blob, SQL, the filesystem or a store of your own, and over any index backend that supports scopes.

```python
from dataclasses import dataclass, replace

from kvtsjl import Keep, KvSet, MemoryKvStore, MemoryTermIndex, Put, SerDe
from kvtsjl.store.schema import Field, OrderBy


@dataclass
class Doc:
    title: str
    kind: str
    views: int = 0


@dataclass
class Find:                       # the store's indexes, named and typed
    words: MemoryTermIndex


docs = KvSet.with_str_keys("docs", value_serde=SerDe.json_dataclass(Doc), scope_schema=("tenant",))
find = Find(words=MemoryTermIndex(terms_of=lambda key, doc: doc.title.lower().split()))

primary, replica = MemoryKvStore(docs), MemoryKvStore(docs)
store = primary.mirror(replica).indexed_as(find).scoped(tenant="acme")

store.set("q2", Doc("Q2 report", kind="report", views=40))  # primary, replica, then the index
store.set("q3", Doc("Q3 report", kind="report"))
store.set("offsite", Doc("Offsite", kind="memo"))
store.update("q3", lambda d: Put(replace(d, views=d.views + 1)) if d else Keep())

assert store.via.words("q3") == [Doc("Q3 report", kind="report", views=1)]  # found, read from the store

KIND = Field[Doc, str]("kind", lambda d: d.kind)
VIEWS = Field[Doc, int]("views", lambda d: d.views)
for key, doc in store.scan(where=KIND.eq("report"), order_by=[OrderBy(VIEWS, descending=True)],
                           include_values=True):
    print(key, doc)        # q2, then q3; never another tenant's document
```

`store.explain(...)` shows where each part of a scan runs. Here every store sorts and filters in process; a SQL store that declares `kind` and `views` as columns runs both in its `WHERE` and `ORDER BY`:

```text
IndexedKvStore: pushed={all→authority} residual=AlwaysTrue
  MirrorKvStore: pushed={all→authority} residual=AlwaysTrue
    Sort: pushed={(none)} residual=order_by(views desc)
      MemoryKvStore: pushed={(none)} residual=FieldEq
```

## The idea

kvtsjl has two kinds of keyed collection, and builds both the same way:

| | Store | Index |
|---|---|---|
| What your code holds | `KvStore[K, V]` — `get`, `set`, `delete`, `scan`, `update`, streams | `Index[Q, K, V, M]` — `search` by a query `Q`; `get` the metadata `M` it keeps per key |
| Its schema: what, not where | `KvSet` — name and version, key and value serdes, scope kinds, TTL | `IndexSet` — ids, metadata serde, how a value becomes a vector and a document |
| Its backend: where | `KvBackend` — Redis, S3, GCS, Azure Blob, SQL, files, yours | `IndexBackend` — Chroma, or yours: pgvector, Qdrant, OpenSearch, … |
| In RAM, for tests | `MemoryKvStore` | `MemoryKeyIndex`, `MemoryTermIndex`, `MemoryVectorIndex` |

Both are `KeyMap`s, typed maps from a key, so both scope the same way, bind their keys to a medium the same way, and compose with one algebra. Your code depends on `KvStore` and `Index`, never on a medium's types: swapping Redis for S3, or one vector database for another, changes a constructor.

**Stores compose into stores.** Each combinator takes stores and returns a store, so they nest without limit and every operation works through all of them:

| To | Use |
|---|---|
| replicate writes to a second store | `primary.mirror(replica)` |
| read through to an older or slower store, copying what it finds | `cache.fallback_read(source)`, then `fill_missing()` |
| keep one record across several stores, with one commit point | `KvStore.zip_with(Record, commit_part=…, …)` |
| keep indexes in step with every write | `store.indexed(…)` / `store.indexed_as(bundle)` |
| isolate a tenant, a user, a version — store and indexes together | `store.scoped(tenant=…)`, `store.beneath()` |
| change how keys or values look | `map`, `imap`, `imap_keys` |
| follow a reference into another store | `then`, `then_with`, `expand` |
| hand out read-only access | `store.readonly()` |

**Indexes follow the store.** Attach them with `store.indexed(...)`, or name them in a dataclass with `store.indexed_as(bundle)` and reach each one, typed, as `store.via.<name>`. Every write and delete updates each index after the record is committed. A search returns the values, read back from the store; `search_hits` returns the keys with what the index keeps — score, document, metadata. A scoped view's indexes are scoped too, and search only that scope inside the engine's own search, never by trimming a global top-k. A document whose text has not changed is not embedded again.

**Compositions obey laws.** Every composition declares what each store and index is to the record — the commit point, a part written before it, a copy or index derived after it, a fallback read after it — and every operation follows from that: the order of writes and removals, what a read fills, what a failure means. A reader never sees a record whose parts are missing, a stale copy is never written back, and an error says whether the record was committed (`PartialSyncError`: a copy or index is behind) or not (`UncommittedWriteError`). The twelve laws are in [Composition](https://github.com/mashin-io/kvtsjl/blob/main/docs/composition.md).

**Bring your own backend, for a store or an index.** A storage backend implements five methods — `get`, `set`, `delete`, `scan_entries`, `clone_with_scope` — with two more for atomic `update` and two for streaming. A vector index backend implements six — `get`, `set`, `delete`, `search`, `upsert`, `merge_data` — and scopes by id prefix or by a field you declare. Either one gets the whole algebra: composition, scopes, indexes kept in step, and queries that run in the medium where it can. See [Extending](https://github.com/mashin-io/kvtsjl/blob/main/docs/extending.md).

**Your data stays yours.** A write stores your value and what the medium already keeps — nothing else. The document above, in Redis, is the key `docs:v1:tenant:acme:q3` holding `{"title":"Q3 report","kind":"report","views":1}`. An index entry is your document, its vector and the metadata you chose, under an id that carries its scope (`user:alice:n1`) or in a scope field you declared. No kvtsjl metadata, tags or sidecar files, so any other client reads both as they are.

## What you can build

### An agent's memory

Notes per user, found by their words or their meaning. The schemas come first — a `KvSet` for the notes, an `IndexSet` for what the vector index keeps — and the backends second, so moving from tests to production changes only the second half. A user's view of the store is a user's view of its indexes: a search through Alice's view cannot return Bob's notes.

```python
import zlib

from kvtsjl import IndexSet, MemoryVectorIndex, VectorQuery


def embed(text: str) -> list[float]:           # a stand-in for your embedding model
    vec = [0.0] * 64
    for word in text.lower().split():
        vec[zlib.crc32(word.encode()) % 64] += 1.0
    return vec


@dataclass
class Note:
    text: str


# What is stored, and what is indexed: the schemas, independent of any medium.
notes = KvSet.with_str_keys("notes", value_serde=SerDe.json_dataclass(Note), scope_schema=("user",))
by_meaning = IndexSet.with_str_ids("notes", id_serde=SerDe.identity(str), meta_serde=SerDe.identity(dict),
                                   embedding_of=lambda key, note: embed(note.text),  # the vector
                                   document_of=lambda key, note: note.text)          # what it came from


@dataclass
class Recall:                                   # the indexes, named and typed
    words: MemoryTermIndex
    meaning: MemoryVectorIndex


# Where they live: in RAM here, as in tests. In production the same KvSet and
# IndexSet go to a durable store and to an IndexBackend for your search engine.
recall = Recall(
    words=MemoryTermIndex(terms_of=lambda key, note: note.text.lower().split()),
    meaning=MemoryVectorIndex(index_set=by_meaning, merge_data_fn=lambda key, note, meta: meta or {},
                              embed_content=embed),
)
notebook = MemoryKvStore(notes).indexed_as(recall)

alice, bob = notebook.scoped(user="alice"), notebook.scoped(user="bob")
alice.set("n1", Note("prefers the dark theme"))
alice.set("n2", Note("takes her coffee black"))
bob.set("n1", Note("likes a dark roast"))

assert alice.via.words("dark") == [Note("prefers the dark theme")]
assert alice.via.meaning(VectorQuery(content="dark theme please"), limit=1) == [Note("prefers the dark theme")]
assert alice.via.meaning.get("n1").document == "prefers the dark theme"  # an index is a map too
```

### An agent's artifacts

The reports, dashboards and charts an agent produces: what each one is goes in a SQL row you can query, its bytes in object storage. The two are one record. The bytes are written first and the row last, so every row has its file; a delete removes the row first.

```python
import sqlite3
import tempfile
from dataclasses import asdict, fields

from kvtsjl import FilesystemKvStore, KvStore
from kvtsjl.backends.sql import SqlDbField, SqlDbKvSet, SqlDbKvStore, SqliteSqlDbClientAdapter


@dataclass
class About:
    title: str
    kind: str        # report, dashboard, chart, …
    media_type: str
    run: str         # the agent run that made it


@dataclass
class Artifact:
    about: About | None
    content: bytes | None


db = sqlite3.connect(":memory:")  # your database and table; kvtsjl never creates or alters one
db.execute("""CREATE TABLE artifact_about_1 (agent TEXT NOT NULL, id TEXT NOT NULL,
    title TEXT, kind TEXT, media_type TEXT, run TEXT, updated_at REAL NOT NULL, expires_at REAL,
    PRIMARY KEY (agent, id))""")

about_row = SerDe(serializer=asdict, blob_type=dict,
                  deserializer=lambda row: About(**{f.name: row[f.name] for f in fields(About)}))
about = SqlDbKvStore(
    SqlDbKvSet.create(KvSet.with_str_keys("artifact_about", value_serde=about_row, scope_schema=("agent",)),
                      key_field="id", scope_fields=("agent",), fields=[SqlDbField(f.name) for f in fields(About)]),
    adapter=SqliteSqlDbClientAdapter(db),
)
content = FilesystemKvStore(                       # S3KvStore, GcsKvStore or AzureBlobKvStore
    KvSet.with_str_keys("artifact_content", value_serde=SerDe.identity(bytes), scope_schema=("agent",)),
    root=tempfile.mkdtemp(),
)

artifacts = KvStore.zip_with(Artifact, commit_part="about", about=about, content=content)
analyst = artifacts.scoped(agent="analyst")
analyst.set("q3-revenue", Artifact(About("Q3 revenue", "report", "application/pdf", "run-7"), b"%PDF-1.7 ..."))
analyst.set("q3-board", Artifact(About("Q3 board", "dashboard", "text/html", "run-7"), b"<html>...</html>"))

KIND = Field[About, str]("kind", lambda a: a.kind)
assert list(about.scoped(agent="analyst").scan(where=KIND.eq("report"))) == ["q3-revenue"]  # SQL's WHERE
assert analyst.get("q3-revenue").content.startswith(b"%PDF")
assert analyst.set_if_absent("q3-revenue", Artifact(About("Again", "report", "", ""), b"")) is False
```

### Atomic updates on every backend

`update` reads, lets you decide, and writes only if nothing changed in between — retrying if it did. It runs on each backend's own compare-and-swap, never a lock or a read-then-write, and the indexes follow what was written:

| Backend | Conditional replace / remove | Conditional insert |
|---|---|---|
| SQL | `UPDATE`/`DELETE … WHERE` unchanged | `ON CONFLICT DO NOTHING` |
| Redis | `WATCH` … `MULTI` | `SET NX` / `HSETNX` |
| S3 / Azure Blob | `If-Match` ETag | `If-None-Match: *` |
| GCS | `ifGenerationMatch` | `ifGenerationMatch=0` |
| Filesystem | refused: no atomic compare-and-replace | a link that fails if the name is taken |

Each backend is atomic on its own. Across backends, a composition orders the writes around one commit point rather than running a distributed transaction; over a SQL store in your transaction, it [keeps that order inside your transaction](https://github.com/mashin-io/kvtsjl/blob/main/docs/composition.md#writing-a-record-in-your-transaction).

### Queries and searches that run where the data is

A scan takes filters (`eq`, `is_in`, `startswith`, `contains`, `lt`…`ge`, `is_null`, and `&`, `|`, `~`), ordering with keyset resume (`order_by`, `after=`), the first row of each group (`distinct_on`), and a cheap change token for a scope (`tally()`), and they mean the same on every store. SQL runs what its declared columns cover; any other store runs it in process. `explain()` says which, and `Pushdown.STRICT` refuses anything that would run in process. A search runs in its index's engine, with the engine's own query type — a term, a `VectorQuery`, a `ChromaQuery` with metadata and document filters. See [Queries and updates](https://github.com/mashin-io/kvtsjl/blob/main/docs/queries-and-updates.md) and [Indexes](https://github.com/mashin-io/kvtsjl/blob/main/docs/indexes.md).

### Values bigger than memory

`set_stream` and `read_stream` move a value a chunk at a time, through compression and through `mirror` and `fallback_read`, so one store's read streams into another's write. See [Backends](https://github.com/mashin-io/kvtsjl/blob/main/docs/backends.md#streaming).

## How it works

One call, through a composed store — the artifacts from above, replicated and indexed by meaning:

```text
your code     analyst.set("q3-revenue", artifact)
              analyst.via.similar(VectorQuery(content="revenue"))
   │
composition   scoped(agent="analyst")    narrows every store and index
   │           └ indexed_as(Find(similar=…)) ──► vector index     (4)
   │              └ mirror(replica) ───────────► replica          (3)
   │                 └ zip_with(Artifact, commit_part="about")
   │                    ├ content ─────────────► S3 object        (1)
   │                    └ about ───────────────► SQL row          (2)
   │
   │          write (1)→(2)→(3)→(4) · remove (2)→(1)→(3)→(4)
   │          (2) is the commit point: a reader that finds the row
   │          finds the file; a failure says which side it fell on
   │
schema        KvSet per store              IndexSet per index
   │          key, value, scope, TTL       id, metadata, vector, text
   │
backend       KvBackend                    IndexBackend
   │          SQL row   agent='analyst', id='q3-revenue', title, …
   │          S3 object artifact_content/v1/agent%3Aanalyst%3Aq3-revenue
   │          index id  agent:analyst:q3-revenue, with its vector
   │
medium        Redis · S3 · GCS · Azure Blob · SQL · files · yours
              Chroma · yours: pgvector, Qdrant, OpenSearch, …
              native features only: SET NX, If-Match, WHERE, …
```

A search goes the other way: the vector index finds keys inside the analyst's scope, and the values are read back through the same composition.

## Backends

**Stores**

| Store | Install | Built with | Per-write TTL | Atomic `update` | Streams | Filters and order run in |
|---|---|---|---|---|---|---|
| SQL (SQLite included; any DB-API via an adapter) | core | `SqlDbKvStore(sql_kvset, adapter=…)` | yes | yes | no | the database (declared columns) |
| Redis | `redis` | `RedisKvStore.flat(kvset, client)` | yes (`hash_collection`: no) | yes | no | process |
| S3 / MinIO | `s3` | `S3KvStore(kvset, client=…, bucket=…)` | when provisioned | yes | yes | process |
| GCS | `gcs` | `GcsKvStore(kvset, bucket=…)` | when provisioned | yes | yes | process |
| Azure Blob | `azure` | `AzureBlobKvStore(kvset, container=…)` | when provisioned | yes | yes | process |
| Filesystem | core | `FilesystemKvStore(kvset, root=…)` | when provisioned | insert only | yes | process |
| Memory (tests) | core | `MemoryKvStore(kvset)` | yes | yes | buffers | process |

"When provisioned" means a store built with a TTL mode that uses a standard header or platform field (`S3TtlMode.EXPIRES`, `GcsTtlMode.CUSTOM_TIME`, …).

**Indexes**

| Index | Install | Finds | Query | Under a scope | Lives in |
|---|---|---|---|---|---|
| `ChromaVectorIndex` | `chroma` | nearest by vector, filtered by metadata or text | `ChromaQuery` | not yet | ChromaDB |
| `MemoryVectorIndex` (tests) | core | nearest by vector, exact | `VectorQuery` | yes | RAM |
| `MemoryTermIndex` (tests) | core | keys holding a term | a term | yes | RAM |
| `MemoryKeyIndex` (tests) | core | whether a key is present | a key | yes | RAM |
| yours | — | what your engine finds | your query type | by id prefix or a declared field | your engine |

Values: Pydantic models (`pydantic`), compression (`gzip`/`zlib` in core, `zstd`, `lz4`). `pip install 'kvtsjl[all]'` installs every extra. Setup, TTL and expiry, compression and streaming are in [Backends](https://github.com/mashin-io/kvtsjl/blob/main/docs/backends.md); indexes in [Indexes](https://github.com/mashin-io/kvtsjl/blob/main/docs/indexes.md).

## Compared with

- **Your storage clients** (redis-py, boto3, the SQL driver, chromadb): kvtsjl sits on top of them — you construct and own the client, the table and the collection. It adds types, one API, composition, conditional writes, and indexes kept in step across all of them.
- **Cache libraries** (dogpile.cache, cachetools, aiocache): a cache is one composition here, not the whole library. They memoize functions and offer async; kvtsjl does not.
- **Uniform KV and file layers** (minimalkv, fsspec): uniform byte access across media. kvtsjl adds typed values, records across stores with a write order, indexes, and queries.
- **Vector-store wrappers** (LangChain, LlamaIndex): there, the index is the store. Here an index is derived from your store and kept in step with every write, and the same algebra and scopes govern both; kvtsjl is not an LLM framework.

Not for: async code, transactions that span several backends, joins or an ad hoc query language, or analytics over large scans.

## Documentation

- [Concepts](https://github.com/mashin-io/kvtsjl/blob/main/docs/concepts.md) — stores and indexes, their schemas and backends, scopes, footprint-free storage, errors
- [Composition](https://github.com/mashin-io/kvtsjl/blob/main/docs/composition.md) — every combinator, records across stores, the laws, transactions, copies and fills
- [Indexes](https://github.com/mashin-io/kvtsjl/blob/main/docs/indexes.md) — exact, term and vector indexes, scoped search, Chroma
- [Queries and updates](https://github.com/mashin-io/kvtsjl/blob/main/docs/queries-and-updates.md) — filters, order, `distinct_on`, `tally`, pushdown, `update`
- [Backends](https://github.com/mashin-io/kvtsjl/blob/main/docs/backends.md) — setup per backend, TTL and expiry, compression, streaming
- [Extending](https://github.com/mashin-io/kvtsjl/blob/main/docs/extending.md) — your own store backend, index backend, serde or composition

## Contributing

About 1,600 tests run one behavioral suite over every backend (against moto, fakeredis, in-memory GCS and Azure fakes, SQLite, and optionally the GCS and Azure emulators). See [CONTRIBUTING.md](https://github.com/mashin-io/kvtsjl/blob/main/CONTRIBUTING.md).

## License

Apache License 2.0 — see [LICENSE](https://github.com/mashin-io/kvtsjl/blob/main/LICENSE).
