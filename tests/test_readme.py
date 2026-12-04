"""The README says only what a run shows.

Every Python block in it runs, in order, in one namespace, with nothing
beyond the core installed; the plan it prints is the plan ``explain()``
gives; what it says lands in Redis is what lands there; and every link
from it and from ``docs/`` to this repository names a file and a heading
that exist.
"""

from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
import re
import sys
from types import ModuleType
from typing import Any

import boto3
import fakeredis
from moto import mock_aws
import pytest

from kvtsjl import (
    IndexSet,
    Keep,
    KvSet,
    KvStore,
    MemoryKvStore,
    MemoryVectorIndex,
    Put,
    SerDe,
    VectorQuery,
)
from kvtsjl.backends.redis import RedisKvStore
from kvtsjl.backends.s3 import S3KvStore

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
REPO = "https://github.com/mashin-io/kvtsjl/blob/main/"
PAGES = [README, ROOT / "CONTRIBUTING.md", *sorted((ROOT / "docs").glob("*.md"))]


def _blocks(text: str, lang: str) -> list[tuple[int, str]]:
    return [
        (text[: m.start()].count("\n") + 2, m.group(1))
        for m in re.finditer(rf"```{lang}\n(.*?)```", text, re.S)
    ]


def _run_readme() -> dict[str, Any]:
    """Run the blocks as one module, as a reader pasting them into a file would."""
    module = ModuleType("readme")
    sys.modules[module.__name__] = module  # a dataclass looks its module up by name
    try:
        for line, code in _blocks(README.read_text(), "python"):
            exec(compile(code, f"README.md:{line}", "exec"), module.__dict__)  # noqa: S102
    finally:
        del sys.modules[module.__name__]
    return module.__dict__


def test_every_python_block_runs_in_order() -> None:
    namespace = _run_readme()
    assert {"store", "notebook", "artifacts"} <= namespace.keys()


def test_the_plan_shown_is_the_plan_explain_gives() -> None:
    ns = _run_readme()
    shown = [code for _, code in _blocks(README.read_text(), "text") if "pushed=" in code]
    assert len(shown) == 1
    plan = ns["store"].explain(
        where=ns["KIND"].eq("report"), order_by=[ns["OrderBy"](ns["VIEWS"], descending=True)]
    )
    assert str(plan).strip() == shown[0].strip()


def _one_more_view(doc: Any) -> Put[Any] | Keep:
    return Put(replace(doc, views=doc.views + 1)) if doc is not None else Keep()


def test_what_the_readme_says_lands_in_redis_does(fake_redis: fakeredis.FakeRedis) -> None:
    ns = _run_readme()
    docs: KvSet[str, Any, str, bytes] = ns["docs"]
    store = RedisKvStore.flat(docs, fake_redis).scoped(tenant="acme")
    store.set("q3", ns["Doc"]("Q3 report", kind="report"))
    store.update("q3", _one_more_view)

    claim = re.search(r"the key `([^`]+)` holding `([^`]+)`", README.read_text())
    assert claim is not None
    key, value = claim.groups()
    assert fake_redis.keys() == [key.encode()]
    assert fake_redis.get(key) == value.encode()


def test_an_index_entry_is_under_the_id_the_readme_shows() -> None:
    ns = _run_readme()
    claim = re.search(r"an id that carries its scope \(`([^`]+)`\)", README.read_text())
    assert claim is not None
    meaning = ns["recall"].meaning
    assert claim.group(1) in meaning._root.records  # pyright: ignore[reportPrivateUsage]


def test_the_object_key_shown_is_the_key_s3_stores() -> None:
    claim = re.search(r"S3 object (\S+)", README.read_text())
    assert claim is not None
    kvset = KvSet.with_str_keys(
        "artifact_content", value_serde=SerDe.identity(bytes), scope_schema=("agent",)
    )
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket="artifacts")
        S3KvStore(kvset, client=client, bucket="artifacts").scoped(agent="analyst").set(
            "q3-revenue", b"%PDF"
        )
        stored = client.list_objects_v2(Bucket="artifacts")["Contents"]
    assert [o.get("Key") for o in stored] == [claim.group(1)]


def test_the_composition_drawn_runs_and_its_index_ids_carry_the_scope() -> None:
    """The diagram's store: the README's artifacts, replicated, indexed by meaning, scoped."""
    ns = _run_readme()
    claim = re.search(r"index id  (\S+), with its vector", README.read_text())
    assert claim is not None

    def embed(text: str) -> list[float]:
        return [float(text.lower().count(c)) for c in "aeioun"]

    similar: MemoryVectorIndex[str, Any, dict[str, Any], str, dict[str, Any], Any] = (
        MemoryVectorIndex(
            index_set=IndexSet.with_str_ids(
                "artifacts",
                id_serde=SerDe.identity(str),
                meta_serde=SerDe.identity(dict),
                embedding_of=lambda _key, artifact: embed(artifact.about.title),
                document_of=lambda _key, artifact: artifact.about.title,
            ),
            merge_data_fn=lambda _key, _artifact, meta: meta or {},
            embed_content=embed,
        )
    )
    as_json = SerDe[Any, bytes](
        serializer=lambda a: json.dumps([asdict(a.about), a.content.decode()]).encode(),
        deserializer=lambda b: ns["Artifact"](
            ns["About"](**json.loads(b)[0]), json.loads(b)[1].encode()
        ),
        blob_type=bytes,
    )
    replica = MemoryKvStore(
        KvSet.with_str_keys("replica", value_serde=as_json, scope_schema=("agent",))
    )
    artifacts: KvStore[str, Any] = ns["artifacts"]
    analyst = artifacts.mirror(replica).indexed(similar).scoped(agent="analyst")

    artifact = ns["Artifact"](
        ns["About"]("Q3 revenue", "report", "application/pdf", "run-7"), b"%PDF"
    )
    analyst.set("q3-revenue", artifact)
    assert analyst.search(analyst.indexes[0], VectorQuery(content="Q3 revenue"), limit=1) == [
        artifact
    ]
    assert replica.scoped(agent="analyst").get("q3-revenue") == artifact
    assert list(similar._root.records) == [claim.group(1)]  # pyright: ignore[reportPrivateUsage]


def _anchor(heading: str) -> str:
    text = re.sub(r"[`*_]", "", heading.strip()).lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def _anchors(page: Path) -> set[str]:
    text = re.sub(r"```.*?```", "", page.read_text(), flags=re.S)
    return {_anchor(h) for h in re.findall(r"^#{1,6} (.+)$", text, re.M)}


def _links(page: Path) -> list[tuple[Path, str]]:
    """Each link to this repository, as the file it names and its anchor."""
    found: list[tuple[Path, str]] = []
    for target in re.findall(r"\]\(([^)\s]+)\)", page.read_text()):
        if target.startswith(REPO):
            path, _, anchor = target[len(REPO) :].partition("#")
            found.append((ROOT / path, anchor))
        elif target.startswith("#"):
            found.append((page, target[1:]))
        elif not re.match(r"[a-z]+:", target):
            path, _, anchor = target.partition("#")
            found.append(((page.parent / path).resolve(), anchor))
    return found


@pytest.mark.parametrize("page", PAGES, ids=[p.relative_to(ROOT).as_posix() for p in PAGES])
def test_every_link_names_a_file_and_heading_that_exist(page: Path) -> None:
    links = _links(page)
    assert links or page.name == "CONTRIBUTING.md"
    for path, anchor in links:
        assert path.exists(), f"{page.name} links to missing {path}"
        if anchor and path.suffix == ".md":
            assert anchor in _anchors(path), (
                f"{page.name} links to missing #{anchor} in {path.name}"
            )


def test_readme_links_reach_the_repository_by_url() -> None:
    """PyPI shows the README without the repository, so a relative link finds nothing."""
    for target in re.findall(r"\]\(([^)\s]+)\)|src=\"([^\"]+)\"", README.read_text()):
        url = next(t for t in target if t)
        assert url.startswith(("https://", "#")), url
