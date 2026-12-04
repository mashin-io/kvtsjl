"""A dataclass stored as JSON reads back as written, or is refused when made.

``SerDe.json_dataclass`` needs nothing installed. JSON hands some types back
as something else — a datetime as a string, a tuple as a list, a nested
dataclass as a dict — so a field of such a type is refused when the serde is
made, not discovered when a value comes back wrong. Keys default to the
collection's own blob type, so the common collection needs one serde.
"""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from datetime import UTC, datetime
import math
from typing import Any, Literal, Optional, assert_type

import pytest

from kvtsjl import KvSet, MemoryKvStore, SerDe
from kvtsjl.exceptions import KvStoreSerDeError
from kvtsjl.serde import JsonValue


@dataclass
class Doc:
    title: str
    views: int = 0
    score: float = 0.5
    draft: bool = True
    note: str | None = None
    legacy: Optional[int] = None  # noqa: UP045 - the typing spelling must work too
    tags: list[str] = field(default_factory=list[str])
    counts: dict[str, int] = field(default_factory=dict[str, int])
    grid: list[list[float | None]] = field(default_factory=list[list[float | None]])
    kind: Literal["report", "memo", 3, True, None] = "report"
    extra: JsonValue = None


FULL = Doc(
    title="Q3",
    views=7,
    score=1.25,
    draft=False,
    note="n",
    legacy=4,
    tags=["a", "b"],
    counts={"x": 1},
    grid=[[1.5, None], []],
    kind="memo",
    extra={"deep": [1, "two", {"three": None}]},
)


def test_a_dataclass_reads_back_as_written() -> None:
    serde = SerDe.json_dataclass(Doc)
    assert serde.blob_type is bytes
    assert serde.deserialize(serde.serialize(FULL)) == FULL
    assert serde.deserialize(b'{"title":"t"}') == Doc(title="t")


def test_it_is_compact_json_of_the_fields() -> None:
    assert SerDe.json_dataclass(Doc).serialize(Doc(title="t")) == (
        b'{"title":"t","views":0,"score":0.5,"draft":true,"note":null,"legacy":null,'
        b'"tags":[],"counts":{},"grid":[],"kind":"report","extra":null}'
    )


def test_a_store_of_dataclasses_needs_only_the_value_serde() -> None:
    docs = KvSet.with_str_keys("docs", value_serde=SerDe.json_dataclass(Doc))
    assert_type(docs, KvSet[str, Doc, str, bytes])
    store = MemoryKvStore(docs)
    store.set("d1", FULL)
    assert store.get("d1") == FULL
    assert list(store.scan()) == ["d1"]


def test_bytes_keys_default_to_bytes() -> None:
    docs = KvSet.with_bytes_keys("docs", value_serde=SerDe.json_dataclass(Doc))
    assert_type(docs, KvSet[bytes, Doc, bytes, bytes])
    store = MemoryKvStore(docs)
    store.set(b"d1", FULL)
    assert store.get(b"d1") == FULL
    assert list(store.scan()) == [b"d1"]


def test_a_key_serde_still_maps_your_keys() -> None:
    upper = SerDe[str, str](serializer=str.upper, deserializer=str.lower, blob_type=str)
    store = MemoryKvStore(KvSet.with_str_keys("docs", key_serde=upper, value_serde=SerDe.utf8_bytes()))
    store.set("d1", "v")
    assert store.kvset.key_serde.serialize("d1") == "D1"
    assert list(store.scan()) == ["d1"]


@dataclass
class When:
    at: datetime


@dataclass
class Nested:
    doc: Doc


@dataclass
class Pair:
    xy: tuple[int, int]


@dataclass
class Loose:
    data: Any


@dataclass
class BareList:
    items: list  # type: ignore[type-arg]


@dataclass
class IntKeys:
    m: dict[int, str]


@dataclass
class BytesLiteral:
    k: Literal[b"x"]


@dataclass
class SetOf:
    s: set[str]


@dataclass
class UnionWithDate:
    v: str | datetime


@dataclass
class ListOfDates:
    v: list[datetime]


@dataclass
class DictOfDates:
    v: dict[str, datetime]


type Stamp = datetime


@dataclass
class Aliased:
    at: Stamp


@dataclass
class Derived:
    a: int
    b: int = field(init=False, default=0)


@dataclass
class Seeded:
    a: int
    seed: InitVar[int]

    def __post_init__(self, seed: int) -> None:
        self.a += seed


@dataclass
class Unresolvable:
    v: NotDefinedAnywhere  # type: ignore[name-defined]  # noqa: F821


REFUSED: list[tuple[type[Any], str]] = [
    (When, "When.at"),
    (Nested, "Nested.doc"),
    (Pair, "Pair.xy"),
    (Loose, "Loose.data"),
    (BareList, "BareList.items"),
    (IntKeys, "IntKeys.m"),
    (BytesLiteral, "BytesLiteral.k"),
    (SetOf, "SetOf.s"),
    (UnionWithDate, "UnionWithDate.v"),
    (ListOfDates, "ListOfDates.v"),
    (DictOfDates, "DictOfDates.v"),
    (Aliased, "Aliased.at"),
    (Derived, "Derived.b"),
    (Seeded, "seed"),
    (Unresolvable, "Unresolvable"),
]


@pytest.mark.parametrize(("cls", "named"), REFUSED, ids=[c.__name__ for c, _ in REFUSED])
def test_a_field_json_would_change_is_refused_when_made(cls: type[Any], named: str) -> None:
    with pytest.raises(TypeError, match=named):
        SerDe.json_dataclass(cls)


def test_only_a_dataclass_is_taken() -> None:
    with pytest.raises(TypeError, match="takes a dataclass"):
        SerDe.json_dataclass(dict)  # type: ignore[type-var]
    with pytest.raises(TypeError, match="takes a dataclass"):
        SerDe.json_dataclass(FULL)  # type: ignore[arg-type]


def test_a_value_its_type_does_not_hold_is_not_written_as_a_string() -> None:
    serde = SerDe.json_dataclass(Doc)
    with pytest.raises(KvStoreSerDeError):
        serde.serialize(Doc(title=datetime.now(UTC)))  # type: ignore[arg-type]
    with pytest.raises(KvStoreSerDeError):
        serde.serialize(Doc(title="t", score=math.nan))


def test_a_stored_object_it_cannot_build_is_an_error() -> None:
    serde = SerDe.json_dataclass(Doc)
    with pytest.raises(KvStoreSerDeError):
        serde.deserialize(b'{"title":"t","unknown":1}')
    with pytest.raises(KvStoreSerDeError):
        serde.deserialize(b"[1,2]")
