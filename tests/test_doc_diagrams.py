"""The diagrams in ``docs/`` draw what the code does.

Each Mermaid block is read back and checked against the library: a class
diagram's arrows against the classes, the composition's sequence against the
order a composed store really writes and removes in and the error each failure
really raises, and the index sequence against the calls a write and a search
really make.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import importlib
import inspect
from pathlib import Path
import re
from typing import Any

import pytest

from kvtsjl import (
    IndexSet,
    KvSet,
    KvStore,
    MemoryKvStore,
    MemoryTermIndex,
    MemoryVectorIndex,
    PartialSyncError,
    SerDe,
    VectorQuery,
)
from kvtsjl.exceptions import UncommittedWriteError

DOCS = Path(__file__).resolve().parents[1] / "docs"
MODULES = ("kvtsjl", "kvtsjl.store.leaf", "kvtsjl.bind", "kvtsjl.bind.namespace")


def _diagrams(page: str, kind: str) -> list[str]:
    blocks = re.findall(r"```mermaid\n(.*?)```", (DOCS / page).read_text(), re.S)
    found = [b for b in blocks if b.lstrip().startswith(kind)]
    assert found, f"no {kind} in {page}"
    return found


def _resolve(name: str) -> type[Any]:
    for module in MODULES:
        found = getattr(importlib.import_module(module), name, None)
        if isinstance(found, type):
            return found
    raise AssertionError(f"the diagram names {name}, which kvtsjl does not define")


# --- the layers (concepts.md) -------------------------------------------------


def _annotation_of(owner: type[Any], attr: str) -> str:
    """What ``owner.attr`` is declared as: a field, a property, or an init parameter."""
    for klass in owner.__mro__:
        if attr in klass.__dict__.get("__annotations__", {}):
            return str(klass.__annotations__[attr])
        member = klass.__dict__.get(attr)
        if isinstance(member, property) and member.fget is not None:
            return str(member.fget.__annotations__.get("return", ""))
    parameter = inspect.signature(owner.__init__).parameters.get(attr)
    assert parameter is not None, f"{owner.__name__} has no {attr}"
    return str(parameter.annotation)


def test_the_layers_drawn_are_the_classes() -> None:
    (diagram,) = _diagrams("concepts.md", "classDiagram")
    checked = 0
    for line in diagram.splitlines():
        line = line.strip()
        if m := re.fullmatch(r"(\w+) <\|-- (\w+)", line):
            parent, child = m.groups()
        elif m := re.fullmatch(r"(\w+) --\|> (\w+)", line):
            child, parent = m.groups()
        elif m := re.fullmatch(r"(\w+) (?:-->|o--) (\w+) : (\w+)", line):
            owner, held, attr = m.groups()
            assert held in _annotation_of(_resolve(owner), attr), f"{owner}.{attr} is not a {held}"
            checked += 1
            continue
        else:
            continue
        assert issubclass(_resolve(child), _resolve(parent)), f"{child} is not a {parent}"
        checked += 1
    assert checked >= 10

    for name, body in re.findall(r"class (\w+)(?:~[^~]*~)? \{(.*?)\}", diagram, re.S):
        for method in re.findall(r"(\w+)\(", body):
            assert hasattr(_resolve(name), method), f"{name} has no {method}"


# --- the orders and failures (composition.md) ---------------------------------


@dataclass
class Step:
    section: str  # "set" or "delete"
    op: str  # the call the target receives
    target: str
    fails_with: str | None = None


def _steps() -> list[Step]:
    (diagram,) = _diagrams("composition.md", "sequenceDiagram")
    steps: list[Step] = []
    section = ""
    for line in diagram.splitlines():
        line = line.strip()
        if m := re.match(r"Note over \S+: (\w+):", line):
            section = m.group(1)
        elif m := re.fullmatch(r"you->>(\w+): (\w+).*", line):
            steps.append(Step(section, m.group(2), m.group(1)))
        elif m := re.fullmatch(r"Note right of (\w+): fails: (.+)", line):
            assert steps[-1].target == m.group(1)
            steps[-1].fails_with = m.group(2)
    assert {s.section for s in steps} == {"set", "delete"}
    return steps


class Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.failing: tuple[str, str] | None = None

    def __call__(self, op: str, target: str) -> None:
        self.calls.append((op, target))
        if self.failing == (op, target):
            raise RuntimeError(f"{target} is down")


class RecordingStore(MemoryKvStore[str, str, str, bytes]):
    def __init__(self, name: str, record: Recorder) -> None:
        super().__init__(KvSet.with_str_keys(name, value_serde=SerDe.utf8_bytes()))
        self.name, self.record = name, record

    def set(self, key: str, value: str, **kwargs: Any) -> None:
        self.record("set", self.name)
        super().set(key, value, **kwargs)

    def delete(self, key: str) -> bool:
        self.record("delete", self.name)
        return super().delete(key)


class RecordingIndex(MemoryTermIndex[str, Any]):
    def __init__(self, record: Recorder) -> None:
        super().__init__(terms_of=lambda _key, record: (record.about or "").split())
        self.record = record

    def upsert(self, key: str, value: Any, meta: None) -> None:
        self.record("upsert", "index")
        super().upsert(key, value, meta)

    def delete(self, key: str) -> bool:
        self.record("delete", "index")
        return super().delete(key)


@dataclass
class Artifact:
    about: str | None
    content: str | None


def _composition(record: Recorder) -> KvStore[str, Artifact]:
    about, content = RecordingStore("about", record), RecordingStore("content", record)
    replica = KvStore.zip_with(
        Artifact,
        commit_part="about",
        about=RecordingStore("replica", record),
        content=RecordingStore("replica", record),
    )
    zipped = KvStore.zip_with(Artifact, commit_part="about", about=about, content=content)
    return zipped.mirror(replica).indexed(RecordingIndex(record))


def _run(section: str, store: KvStore[str, Artifact]) -> None:
    if section == "set":
        store.set("q3", Artifact("Q3 revenue", "%PDF"))
    else:
        store.delete("q3")


def _drawn(section: str) -> list[tuple[str, str]]:
    return [(s.op, s.target) for s in _steps() if s.section == section]


@pytest.mark.parametrize("section", ["set", "delete"])
def test_the_order_drawn_is_the_order_taken(section: str) -> None:
    record = Recorder()
    store = _composition(record)
    store.set("q3", Artifact("Q3 revenue", "%PDF"))
    record.calls.clear()
    _run(section, store)
    # The replica is itself a zip of two parts, drawn as one: law 12.
    taken = [call for i, call in enumerate(record.calls) if call not in record.calls[:i]]
    assert taken == _drawn(section)


ERRORS: dict[str, type[BaseException]] = {
    "UncommittedWriteError": UncommittedWriteError,
    "PartialSyncError": PartialSyncError,
    "the medium's own error": RuntimeError,
}


def _failures() -> Iterator[Step]:
    yield from (s for s in _steps() if s.fails_with is not None)


@pytest.mark.parametrize("step", list(_failures()), ids=lambda s: f"{s.section}-{s.target}")
def test_each_failure_raises_what_the_diagram_says(step: Step) -> None:
    assert step.fails_with is not None
    error_name, _, aftermath = step.fails_with.partition(", ")
    record = Recorder()
    store = _composition(record)
    if step.section == "delete":
        store.set("q3", Artifact("Q3 revenue", "%PDF"))
    record.calls.clear()
    record.failing = (step.op, step.target)

    with pytest.raises(ERRORS[error_name]) as raised:
        _run(step.section, store)
    assert type(raised.value) is ERRORS[error_name]

    drawn = _drawn(step.section)
    reached = drawn[: drawn.index((step.op, step.target)) + 1]
    if aftermath == "the rest skipped":
        assert {c for c in record.calls} == set(reached)
    if aftermath == "nothing removed":
        assert store.get("q3") == Artifact("Q3 revenue", "%PDF")


# --- a write and a search through an index (indexes.md) -----------------------


def _spy(target: Any, names: tuple[str, ...], who: str, calls: list[tuple[str, str]]) -> None:
    for name in names:
        original: Callable[..., Any] = getattr(target, name)

        def spy(
            *args: Any, _original: Callable[..., Any] = original, _name: str = name, **kwargs: Any
        ) -> Any:
            calls.append((who, _name))
            return _original(*args, **kwargs)

        setattr(target, name, spy)


def test_the_calls_drawn_for_a_write_and_a_search_are_the_calls_made() -> None:
    (diagram,) = _diagrams("indexes.md", "sequenceDiagram")
    participants = set(re.findall(r"participant (\w+) as", diagram))
    drawn = [
        (target, method)
        for target, method in re.findall(r"^\s*\w+--?>>(\w+): (\w+)\(", diagram, re.M)
        if target != "store"  # the store is what your code calls, not a spy
    ]
    assert len(drawn) >= 6, drawn
    assert participants == {"you", "store", "below", "index", "engine"}

    def embed(text: str) -> list[float]:
        return [float(text.lower().count(c)) for c in "aeioun"]

    def embedding_of(_key: str, text: str) -> list[float]:
        return embed(text)

    def document_of(_key: str, text: str) -> str:
        return text

    index: MemoryVectorIndex[str, str, dict[str, Any], str, dict[str, Any], Any] = (
        MemoryVectorIndex(
            index_set=IndexSet.with_str_ids(
                "notes",
                id_serde=SerDe.identity(str),
                meta_serde=SerDe.identity(dict),
                embedding_of=embedding_of,
                document_of=document_of,
            ),
            merge_data_fn=lambda _key, _text, meta: meta or {},
            embed_content=embed,
        )
    )
    below = MemoryKvStore(KvSet.with_str_keys("notes", value_serde=SerDe.utf8_bytes()))
    store = below.indexed(index)

    calls: list[tuple[str, str]] = []
    _spy(below, ("set", "batch_get"), "below", calls)
    # A memory index is its own engine: what the diagram sends the engine, it calls itself.
    _spy(index, ("sync", "search", "meta_of"), "index", calls)
    _spy(index, ("get", "upsert"), "engine", calls)

    store.set("n1", "prefers the dark theme")
    assert store.search(index, VectorQuery(content="dark theme"), limit=1) == [
        "prefers the dark theme"
    ]

    assert [c for c in calls if c in set(drawn)] == drawn
    assert hasattr(store, "search_hits")
