# Queries and updates

[← README](https://github.com/mashin-io/kvtsjl/blob/main/README.md)

A scan's filters, order, grouping and change token mean the same on every store; the medium decides only whether it runs them itself. `update` decides from what is stored and writes only if it is unchanged, on each medium's own compare-and-swap.

---

## Filtering a scan by field

Declare a field of the value once — the name a medium stores it under, and how
to read it — and filter any store of that value with it:

```python
from kvtsjl.store.schema import Field

KIND = Field[Artifact, str]("kind", lambda a: a.kind)
MIME = Field[Artifact, str | None]("mime", lambda a: a.mime)
AGENT = Field[Artifact, str | None]("agent", lambda a: a.agent)

store.scan(where=KIND.is_in(["chat", "job"])
                 & MIME.startswith("image/")
                 & (AGENT.eq("alice") | AGENT.is_null()))
```

Every store runs the test on its values, through every view. A SQL view that
declares the field as a column runs it in the `WHERE` instead, and with
nothing left to filter in Python an ordered scan's `limit` goes to SQL too;
`explain()` shows which, and `Pushdown.STRICT` refuses what would run in
Python. The tests are `eq`, `is_in`, `startswith`, `contains` (with
`ignore_case`, which folds ASCII letters only, as SQL's `lower()` does),
`lt` / `le` / `gt` / `ge` (text by code point) and `is_null`. Each is false
where the field is unset, so `~AGENT.eq("alice")` holds for an artifact with
no agent, wherever it runs.

`ModifiedBefore(t)` / `ModifiedAfter(t)` test when an entry was written. A
scan that brings rows without their stat reads it to test them; SQL tests
its clock column instead, so a GC page —
`store.scan(where=ModifiedBefore(cutoff), limit=page, on_unsupported=Pushdown.STRICT)`
— is one query that stops at the page. Redis keeps no write time, so there a
time test holds for nothing.

A SQL adapter takes these through `select(SqlSelect)`, together with the
order, the keyset page and liveness — one request object, so new kinds of
query reach an adapter without changing its signature.

---

## Ordering a scan

Order by fields of the value, and resume just past the last row read:

```python
from kvtsjl.store.schema import After, OrderBy

NEWEST = [OrderBy(CREATED_AT, descending=True), OrderBy(ARTIFACT_ID, descending=True)]

page = list(store.scan(order_by=NEWEST, include_values=True, limit=50))
key, value = page[-1]
more = store.scan(order_by=NEWEST, include_values=True, limit=50,
                  after=After.of(NEWEST, key, value))
```

Every store gives the same order: by each field in turn — an unset field
first ascending, last descending — then by key, ascending; text by code
point. A SQL view that declares every field as a column sorts and pages in
the database. Any other store sorts in process, reading the whole scan (with
a `limit`, it holds only that many rows); `explain()` shows a `Sort`, and
`Pushdown.STRICT` refuses it.

A view of one store under the same keys — `readonly()`, `map`, `imap`,
`then`, a record's commit part — hands the order to that store when it can
give it, so a field's name is the promise that the store's column of that
name holds the field's value. Otherwise the view sorts its own values.
`imap_keys` and stores that merge several always sort themselves: their
ties fall in their own key order.

`After(values, key)` names a place in the order. With only `values`, the
scan resumes past every row with those values — the same place, when the
order tells every row apart, as `NEWEST` does here — so a cursor can carry
just the fields it orders by.

### The first row of each group

`distinct_on` keeps one row per group — the first under the order — such as
the newest version of each file:

```python
latest = store.scan(order_by=NEWEST, distinct_on=[SPACE_ID, FILENAME],
                    where=MIME.startswith("image/"), limit=50)
```

Ranking sees every live row, and `where`, `refine`, `after` and `limit` apply
to the rows it keeps: this returns files whose newest version is an image,
never an older version that happens to be one. A test of the group's own
fields means the same on either side of the ranking, so a medium may run it
first. Rows whose field is unset group together.

A SQL view that declares every field as a column ranks in the database with
a window function, where the adapter supports it (`supports_distinct_on`);
any other store keeps the first row of each group as it reads, holding one
per group. A record assembled from parts ranks its own records, since its
commit part would rank rows whose records may not assemble.

---

## Has this scope changed? `tally()`

```python
t = catalog.scoped(space_kind="assets").tally()   # Tally(count, newest)
etag = f"{t.count}:{t.newest}"
```

`tally(where)` counts the entries `scan(where)` would list and gives the
latest `modified_at` among them, so it moves when an entry is added, removed
or expires, and on a write that moves the time — not on one that keeps or
backdates the clock (`set(..., created_at=…)`). Redis keeps no write time, so
there `newest` is `None` and only the count moves.

SQL answers with one `COUNT(*)` / `MAX(updated_at)` statement where it can
run the whole of `where`; any other store lists the keys and their stats,
never reading a value unless `where` does. `Pushdown.STRICT` refuses wherever
it would list. A view whose rows are its store's — `readonly()`, `map` and
`imap` (with key tests), `imap_keys` and `beneath()` (with none), a record
held whole by one store — tallies on that store. Combining several stores'
tallies into one token is the caller's.

---

### Deciding from what is stored: `update`

Read, decide, write is a race: another writer can land between the read and the write, and one of the two writes is lost. `update` closes it. `decide` is shown what the entry holds — `None` when it is absent or expired — and returns what to do with it:

```python
from kvtsjl import Keep, Put, Remove

store.update(k, lambda v: Keep() if v is not None else Put(compute()))       # get-or-set
store.update(k, lambda v: Put(v + 1) if v is not None else Put(1))           # a counter
store.update(k, lambda v: Remove() if v is not None and stale(v) else Keep())
```

The decision is written only if the entry is still what `decide` saw. If another writer got there first, the entry is read again and `decide` asked again — so `decide` must depend only on what it is shown, and may run more than once. `update` returns what the entry holds afterwards, and raises `KvStoreConflict` if it loses every one of its `attempts`, having written nothing. An expired entry reads as `None` and is replaced in the same conditional step, so it never blocks an update.

`decide` sees the value and nothing else — not the write clock, not the stat. So a guard must test something the value carries. A sweep that picks candidates by when they were written (`ModifiedBefore`) and then removes them with `lambda v: Remove() if v is not None and stale(v) else Keep()` deletes an entry refreshed between the scan and the update: a refresh that moves only the clock leaves the value as it was, `decide` cannot tell, and the swap succeeds because it reads after the refresh. Keep the time in the value — a field every refresh writes, `TOUCHED_AT = Field(…)` — pick candidates with `TOUCHED_AT.lt(cutoff)`, and decide on `v.touched_at < cutoff`.

`batch_update` decides for many keys at once — `decide` sees every current value and returns a decision per key (one it leaves out is kept) — and costs one read and one conditional write per round; only the keys a concurrent writer changed are read and decided again. `update` is `batch_update` of one key. `get_or_set` and `batch_get_or_set` are a read, then an update of the misses: hits cost what a `get` costs, `compute` is asked once per batch, and a value another writer stored first is returned, not overwritten.

```python
store.batch_update(keys, lambda current: {k: Put((v or 0) + 1) for k, v in current.items()})
```

Under it are two primitives, and both are batches — `batch_read_versioned(keys)`, the values and a token for exactly what is stored, and `batch_write_if_unchanged({k: ConditionalWrite(seen, change)})`, which makes each change — the same `Put(v)` or `Remove()` a `decide` returns — only where the entry is still `seen`, and returns the keys it wrote. A medium or composition implements only these; `read_versioned`, `write_if_unchanged` and `set_if_absent` are batches of one:

| Medium | Version | Conditional replace / remove | Conditional insert |
|--------|---------|------------------------------|--------------------|
| SQL | the row's written columns | `UPDATE`/`DELETE … WHERE` they are unchanged | `ON CONFLICT DO NOTHING` |
| Redis | the stored bytes | `WATCH` … `MULTI` | `SET NX` / `HSETNX` |
| S3 | ETag | `If-Match` | `If-None-Match: *` |
| GCS | generation | `ifGenerationMatch` | `ifGenerationMatch=0` |
| Azure Blob | ETag | `If-Match` | `If-None-Match: *` |
| Memory | the entry | one step, no I/O | one step |
| Filesystem | inode and mtime | refused — no atomic compare-and-replace | a link that fails if the name is taken |

A batch is one request where the medium allows it (SQL's fetch and one adapter call per kind of write — `insert_each_if_absent`, `replace_each_if`, `delete_each_if`, each reporting per row, which an adapter may send as one statement; Redis's `MGET`, one pipeline of `SET NX` and one `WATCH`…`EXEC`), and `io_concurrency` requests at a time on object stores. A medium refuses what it cannot do atomically rather than read and then write. A version names what is stored, not when: S3's ETag and Redis's version are the bytes, so a concurrent rewrite of identical bytes is not a change — which matters only to a decision taken on an entry that had expired, and Redis removes those itself. Compositions derive `update` from the laws: the authority's version is the record's; a mirror or an index follows only a write that happened; a fallback's value is seen where the authority has none, and a `Put` writes into the authority — the fallback is never written. Each target receives one batch per round. A zip updates through its `commit_part`, and writes only the parts that changed: those declared `after_commit` once it commits; one written before it refuses to change, since it could not be taken back if the record had changed. A group of child rows has no one version and refuses on its own; as an `after_commit` part it follows its record. A view of a shared row updates its own columns, and only the view that owns rows creates one.
