import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.rag.generator import InvalidGeneration
from app.rag.graph import BibleRAGGraph
from app.rag.service import BibleRAG
from scripts.benchmark_integrated import OPTIONS, measure, paired, summarize


SPAN = dict(book_id="X", chapter=1, start_verse=1, end_verse=1)
ITEM = dict(id="q", question="private query", translation_id="krv",
            answerable=True, relevant_groups=[[SPAN]])


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setattr("app.rag.service.HybridRetriever", Mock())
    monkeypatch.setattr("app.rag.service.BibleGenerator", Mock())
    rag = BibleRAG()
    chunk = dict(SPAN, chunk_id="c", book_name="X", translation_id="krv", text="1. private text")
    rag.retriever.bm25_retriever.chunks = [chunk]
    rag.retriever.search.return_value = [chunk]
    rag.generator.generate.return_value = dict(
        answer="private draft", source_ids=[1], evidence=[dict(source_id=1, quote="wrong")])
    return rag


def test_paired_recovery_only_grades_final_evidence(service):
    pending = []
    original = service.verified_response
    baseline = measure(service, service, ITEM, pending)
    assert baseline["status"] == "abstained" and not pending
    assert baseline["retrieval"]["hit"] == 1 and baseline["gold"]["hit"] == 0
    gate = SimpleNamespace(content='{"sufficient":true,"ids":[1]}')
    service.generator.llm.invoke.side_effect = [gate, SimpleNamespace(content='{"ids":[1]}'), gate]
    graph = measure(BibleRAGGraph(service, **OPTIONS), service, ITEM, pending)
    assert graph["gold"]["full_coverage"] == 1
    assert service.verified_response == original
    assert len(pending) == 1
    assert pending[0][1] == dict(question="private query", answer="private text", quotes=["private text"])
    assert "private" not in json.dumps([baseline, graph])
    assert paired(dict(baseline=[baseline], graph=[graph]))["gained"] == ["q"]
    assert paired(dict(baseline=[graph], graph=[baseline]))["lost"] == ["q"]
    graph["verdict"] = dict(relevant=True, supported=True, complete=False)
    summary = summarize([graph])
    assert summary["quality"]["passed"] == 0
    assert summary["cited_hits"] == summary["cited_full"] == 1


def test_unanswerable_is_separate(service):
    service.generator.generate.return_value["evidence"][0]["quote"] = "private text"
    pending = []
    row = measure(service, service, dict(ITEM, answerable=False), pending)
    assert "gold" not in row
    assert summarize([row])["unanswerable_accepted"] == 1
    assert summarize([row])["accepted"] == 0


def test_invalid_response_counted_without_leaking(service):
    service.generator.generate.side_effect = InvalidGeneration("private")
    row = measure(service, service, ITEM, [])
    assert "private" not in json.dumps(row)
    summary = summarize([row])
    assert summary["errors"] == 1 and summary["retrieval_count"] == 0


def test_unknown_source_is_not_graded(service):
    engine = Mock()
    engine.ask.return_value = dict(sources=[dict(chunk_id="outside")], retrieved_chunks=[])
    with pytest.raises(ValueError, match="Citation capture"):
        measure(engine, service, ITEM, [])


@pytest.mark.parametrize("other", [[], [{"id": "another"}]])
def test_unpaired_rejected(other):
    with pytest.raises(ValueError, match="Unpaired"):
        paired(dict(baseline=[{"id": "q"}], graph=other))
