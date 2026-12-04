# Backends

[← README](https://github.com/mashin-io/kvtsjl/blob/main/README.md)

---

## Building each backend

You construct and own each client; a store only uses it. A `KvSet` describes the collection (its name, version, key and value serdes, scope kinds and TTL), and each backend stores it in its own medium.

```python
docs = KvSet.with_str_keys("docs", value_serde=SerDe.json_dataclass(Doc), scope_schema=("tenant",))

MemoryKvStore(docs)                                          # tests
FilesystemKvStore(docs, root="/var/lib/app")                 # core
RedisKvStore.flat(docs, redis.Redis())                       # kvtsjl[redis]; one key per entry
RedisKvStore.hash_collection(docs, redis.Redis())            # one hash per collection
S3KvStore(docs, client=boto3.client("s3"), bucket="docs")    # kvtsjl[s3]; MinIO too
GcsKvStore(docs, bucket=storage.Client().bucket("docs"))     # kvtsjl[gcs]
AzureBlobKvStore(docs, container=service.get_container_client("docs"))  # kvtsjl[azure]
```

SQL maps a collection onto a table you own — kvtsjl never creates or alters it. Values become columns through a serde to a row (`SqlDbRow`, a mapping of column to value), keys become one or more key columns, and scope kinds become columns too:

```python
doc_to_row = SerDe(serializer=asdict, blob_type=dict,   # a row holds the key and scope columns too
                   deserializer=lambda row: Doc(**{f.name: row[f.name] for f in fields(Doc)}))
rows = KvSet.with_str_keys("docs", value_serde=doc_to_row, scope_schema=("tenant",))
sql_docs = SqlDbKvSet.create(rows, key_field="id", scope_fields=("tenant",),
                             fields=[SqlDbField("title"), SqlDbField("kind"), SqlDbField("views")])
store = SqlDbKvStore(sql_docs, adapter=SqliteSqlDbClientAdapter(sqlite3.connect("app.db")))
```

The table is named after the collection and its version (`docs_1` here) and holds the scope and key columns, the value columns, and `updated_at` / `expires_at` for the write clock and TTL:

```sql
CREATE TABLE docs_1 (
    tenant TEXT NOT NULL, id TEXT NOT NULL,
    title TEXT, kind TEXT, views INTEGER,
    updated_at REAL NOT NULL, expires_at REAL,
    PRIMARY KEY (tenant, id)
);
```

Another database needs a `SqlDbClientAdapter` of its own; SQLite's is the one included. A view may also share a table with others (`shares_table=True`), each owning its own columns — see [Composition](composition.md#optional-zip).

Don't see your system? Implement a `KvBackend` (see [Extending](extending.md)) and every composition works over it.

## Install

```bash
pip install kvtsjl               # core: memory, filesystem, SQL (SQLite) stores

# Optional integrations
pip install 'kvtsjl[pydantic]'   # kvtsjl.serde.pydantic
pip install 'kvtsjl[redis]'      # RedisKvStore
pip install 'kvtsjl[s3]'         # S3KvStore (AWS S3 / MinIO)
pip install 'kvtsjl[gcs]'        # GcsKvStore
pip install 'kvtsjl[azure]'      # AzureBlobKvStore
pip install 'kvtsjl[chroma]'     # ChromaVectorIndex
pip install 'kvtsjl[zstd]'       # SerDe.compressed("zstd", …)
pip install 'kvtsjl[lz4]'        # SerDe.compressed("lz4", …)
pip install 'kvtsjl[all]'        # every optional integration
pip install 'kvtsjl[dev]'        # tests, ruff, pyright + all extras
```

| Extra | Import |
|-------|--------|
| `pydantic` | `from kvtsjl.serde.pydantic import for_pydantic, …` |
| `redis` | `from kvtsjl.backends.redis import RedisKvStore` |
| `s3` | `from kvtsjl.backends.s3 import S3KvStore` |
| `gcs` | `from kvtsjl.backends.gcs import GcsKvStore` |
| `azure` | `from kvtsjl.backends.azure import AzureBlobKvStore` |
| none: SQLite is in the standard library | `from kvtsjl.backends.sql import SqlDbKvStore, SqliteSqlDbClientAdapter` |
| `chroma` | `from kvtsjl.backends.index.chroma import ChromaVectorIndex, ChromaQuery` |
| `zstd` | `SerDe.compressed("zstd", inner_bytes_serde)` |
| `lz4` | `SerDe.compressed("lz4", inner_bytes_serde)` |

---

## Footprint-free storage, TTL and compression

kvtsjl is a typed facade, not a proprietary format. **Default provision writes the value blob and whatever the medium already uses** (mtime, `LastModified`, Redis `EX` on flat keys). There are no `x-amz-meta-kvtsjl-*` keys, object tags, or sidecar files unless you **opt in at construction**.

Per-write TTL follows the same rule:

```python
from datetime import timedelta
from kvtsjl import TtlPolicy

store.set("a", "v")                         # KvSet.ttl_policy
store.set("a", "v", ttl=TtlPolicy.hourly()) # this key only
store.set("a", "v", ttl=TtlPolicy.none())   # never expire this key
store.batch_set({"a": "v", "b": "w"}, ttl=TtlPolicy(ttl_duration=timedelta(minutes=5)))
```

- **Memory**, **Redis flat keys**, and **SQL** honor `ttl=` natively (SQL via declared `updated_at` / `expires_at` columns).
- **Redis HASH collections** raise `KvStoreTtlUnsupported` on explicit `ttl=` (expiry is hash-wide).
- **S3 / GCS / Azure / filesystem** honor `ttl=` only when provisioned: `S3TtlMode.EXPIRES`, `GcsTtlMode.CUSTOM_TIME`, `AzureTtlMode.METADATA`, `FilesystemTtlMode.SIDECAR`. Those modes use a **standard header**, **platform field**, or an **explicit sidecar/metadata key**, not a hidden kvtsjl schema. Defaults (`OBJECT_TIME` / `MTIME`) raise on per-write `ttl=`.
- **Expired entries** on get/scan: default `expiry_gc=ExpiryGc.LAZY_DELETE` removes them from the medium; pass `ExpiryGc.HIDE` to treat as absent and leave cleanup to ops. Call `store.gc_expired(max_entries=N)` on a schedule (or on demand) to delete up to `N` expired entries under the current scope—works even with `HIDE`. Redis flat keys are removed by the server (`EX`); `gc_expired` is a no-op there.
- **A store others point into** — a catalog row that refs or child rows name — uses `ExpiryGc.HIDE`. An expired entry is absent either way, so a reference to it reads as one to a deleted entry; what differs is who deletes it. With `LAZY_DELETE` any read does, at any moment; with `HIDE`, `gc_expired` is the only deleter, so a sweep can find the expired keys first (`expired_keys(limit=N)`), remove what points at them, and then delete them. Deleting in that order is the relation's owner's to decide; kvtsjl runs no cascade across stores.

Compress wire values at the leaf (`gzip` / `zlib` in core; `zstd` / `lz4` via optional extras):

```python
kvset = (
    KvSet.with_str_keys(
        "docs",
        key_serde=SerDe.identity(str),
        value_serde=SerDe.compressed("gzip", SerDe.json_bytes()),
    )
    # or: value_serde=SerDe.json_bytes() >> SerDe.wire_compressed("gzip")
    # or: ... SerDe.utf8_bytes()).with_compressed_value("gzip")
)
store = MemoryKvStore(kvset)
```

Apply compression on the **leaf** `KvSet`, before `.mirror()`, `.fallback_read()` or `.indexed()`.

---

## Streaming

For values too large to hold in memory, `set_stream` and `read_stream` move them a chunk at a time. Everything `set` guarantees still holds: TTL, the write clock, `stat`, `exists` and scan all behave identically for a stream-written value.

```python
blobs = KvSet.with_str_keys(
    "artifacts", key_serde=SerDe.identity(str), value_serde=SerDe.identity(bytes),
)
store = FilesystemKvStore(blobs.with_compressed_value("zstd"), root="/var/cache")

with open("report.xlsx", "rb") as f:
    store.set_stream("report", f, size=os.path.getsize("report.xlsx"))

store.get_to("report", "/tmp/out.xlsx")          # write straight to a path
for chunk in store.read_stream("report") or ():  # or consume chunk by chunk
    ...
```

`read_stream` is the primitive and `get_to` is sugar over it, so one store's read can be handed to another's write with nothing buffered in between — which is how `mirror` and `fallback_read` stream end to end.

**`size` is exact, not a hint.** GCS receives it as `size=` and Azure as `length=`, and both write exactly that many bytes: too small truncates the object, too large fails the upload. Pass `None` when you do not know. Compression withholds it automatically, because the compressed length is not the value's length.

**A store streams when its serde can work chunk by chunk**, which is what `StreamingSerDe` declares — identity trivially, compression with a stateful compressor, UTF-8 with an incremental codec, so a `str`-valued store streams text. JSON cannot: splitting a dict and encoding the pieces gives `{"a": 1}{"b": 2}`, not `{"a": 1, "b": 2}`. A serde that must see the whole value raises rather than buffering behind your back, since buffering is what you called `set_stream` to avoid.

**Chunks need not be whole values.** A serde for `list[Row]` may chunk into `Row`, one JSON line each. `store.streaming(Row)` returns a view typed in the chunk type, checked once against the serde:

```python
rows = catalog.streaming(Row)        # StreamingView[str, Row]
rows.set_stream("today", iter(records))
for row in rows.read_stream("today") or ():
    ...                              # row: Row
```

`readonly()` hands back a read-only view, so it cannot advertise writes.

The same rule governs composition. `mirror`, `fallback_read`, `scoped` and `readonly` reads pass chunks through untouched and stream; `map`, `imap` and `zip` have to see the whole value, so they refuse.

| | streams |
|---|---|
| filesystem, S3, GCS, Azure | yes, natively |
| memory | buffers, and says so |
| Redis, SQL | refuses |
| `mirror`, `fallback_read`, `scoped` | yes |
| `readonly()` | reads only |
| `map` / `imap` / `zip` | refuses |

A failed write leaves the previous value intact — multipart abort, resumable session, uncommitted blocks, or a temp file plus `os.replace` — so a partial value is never visible.
