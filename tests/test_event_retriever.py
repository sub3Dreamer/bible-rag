from types import SimpleNamespace

import pytest

from app.rag.domain_metadata import Catalog, DomainEntry, PassageRange
from app.rag.event_retriever import EventRetriever
from scripts.benchmark_events import measure


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[1, 0], [0, 1], [-1, 0]]

    def embed_query(self, text):
        return [0, 1]


def catalog():
    entries = tuple(DomainEntry(
        event_id=key, title=key, aliases=(f"{key} alias",), topics=("topic",),
        summary="description", event_type="event", source="test", license="test",
        review_status="reviewed", version=2,
        passage_ranges=(PassageRange(book_id="TST", chapter=i, start_verse=1, end_verse=2),))
        for i, key in enumerate(("first", "second", "third"), 1))
    return Catalog("krv", entries, {"third": ("third", "excluded")}, {})


def test_name_and_fallback():
    engine = EventRetriever(catalog(), FakeEmbeddings(), str.split)
    found = engine.route(" ＦIRST   alias ", lambda _: pytest.fail())
    assert found[0].event_id == "first" and found[0].ranges[0].chapter == 1
    assert not hasattr(found[0], "text")
    for question in ("third", "first and second", "other", ""):
        assert engine.route(question, lambda q: [q]) == [question]


def test_empty_and_unreviewed_rejected():
    for entries in ((), (SimpleNamespace(review_status="draft"),)):
        with pytest.raises(ValueError):
            EventRetriever(Catalog("krv", entries, {}, {}), FakeEmbeddings(), str.split)


def test_independent_rankings_and_probe_metrics():
    engine = EventRetriever(catalog(), FakeEmbeddings(), str.split)
    assert engine.search("first", "bm25")[0].event_id == "first"
    assert not engine.search("unmatched", "bm25")
    assert engine.search("first", "dense")[0].event_id == "second"
    cases = [("title", "first", "first"), ("outside", "nothing", None)]
    result = measure(engine, cases, "dense")
    assert result["summary"]["title"]["hit5"] == 0
    assert result["summary"]["outside"]["returned"] == 1
    assert result["changed"] == 0
