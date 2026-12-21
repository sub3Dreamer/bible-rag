from types import SimpleNamespace

import numpy as np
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


def test_optional_phrasing_keeps_default_and_ambiguous_names_safe():
    engine = EventRetriever(catalog(), FakeEmbeddings(), str.split)
    query = "first alias에 대해 알려줘"
    assert engine.route(query, lambda q: q) == query
    assert engine.route(query, lambda _: [], policy="phrasing")[0].event_id == "first"
    for policy in ("phrasing", "agreement", "margin"):
        for text in ("third", "third 설명해 주세요", "first와 second 비교", "first 및 second"):
            assert engine.route(text, lambda q: q, policy=policy) == text


@pytest.mark.parametrize("lexical,dense,accepted", [
    ([4, 1, 0], [.85, .75, .7], True),
    ([4, 3, 0], [.85, .75, .7], False),
    ([4, 1, 0], [.85, .84, .7], False),
    ([4, 1, 0], [.75, .85, .7], False),
    ([4, 4, 0], [.85, .75, .7], False),
    ([4, 1, 0], [np.nan, .75, .7], False),
    ([0, 0, 0], [.85, .75, .7], False),
])
def test_margin_gate(monkeypatch, lexical, dense, accepted):
    engine = EventRetriever(catalog(), FakeEmbeddings(), str.split)
    monkeypatch.setattr(engine, "_scores", lambda q, method: np.array(
        lexical if method == "bm25" else dense))
    selected = engine.route("two words", lambda _: [], policy="margin")
    assert bool(selected) == accepted
    if accepted:
        assert selected[0].event_id == "first"


def test_routing_measurement_separates_fallback_from_false_positive():
    from scripts.benchmark_event_routing import evaluate

    engine = EventRetriever(catalog(), FakeEmbeddings(), str.split)
    cases = [(engine, "positive", "first", "first"), (engine, "negative", "first", None),
             (engine, "negative", "unknown", None)]
    result = evaluate(cases, "name")
    assert result["groups"]["positive"] == {"correct": 1}
    assert result["groups"]["negative"] == {"wrong": 1, "fallback": 1}
    assert result["changed"] == []
