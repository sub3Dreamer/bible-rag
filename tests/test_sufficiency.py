from unittest.mock import Mock

import pytest

from app.rag.graph import BibleRAGGraph
from app.rag.service import BibleRAG
from app.rag.sufficiency import assess
from scripts.benchmark_sufficiency import summarize


CHUNK = dict(chunk_id="a", text="sample")


@pytest.mark.parametrize("raw", [
    "{", "[]", None, '{"sufficient":1,"ids":[1]}', '{"sufficient":true,"ids":[]}',
    '{"sufficient":false,"ids":[1]}', '{"sufficient":true,"ids":[true]}',
    '{"sufficient":true,"ids":[2]}', '{"sufficient":true,"ids":[1,1]}',
    '{"sufficient":true,"ids":[1],"answer":"draft"}',
])
def test_invalid(raw):
    llm = Mock()
    llm.invoke.return_value.content = raw
    assert assess(llm, "query", [CHUNK]) == "invalid"


@pytest.fixture
def pair(monkeypatch):
    monkeypatch.setattr("app.rag.service.HybridRetriever", Mock())
    monkeypatch.setattr("app.rag.service.BibleGenerator", Mock())
    service = BibleRAG()
    service.retriever.bm25_retriever.chunks = []
    service.retriever.search.return_value = [CHUNK]
    return service, BibleRAGGraph(service, routing=True, check_evidence=True)


@pytest.mark.parametrize("raw", ['{"sufficient":false,"ids":[]}', "bad"])
def test_block_before_generation(pair, raw):
    service, graph = pair
    service.generator.llm.invoke.return_value.content = raw
    result = graph.ask("query")
    assert result == service.abstain("query", [CHUNK])
    service.generator.generate.assert_not_called()


def test_empty_skips_check(pair):
    service, graph = pair
    service.retriever.search.return_value = []
    assert graph.ask("query")["retrieved_chunks"] == []
    service.generator.llm.invoke.assert_not_called()


@pytest.mark.parametrize("quote,accepted", [("sample", True), ("invented", False)])
def test_pass_still_requires_verification(pair, quote, accepted):
    service, graph = pair
    service.retriever.bm25_retriever.search.return_value = [CHUNK]
    service.generator.llm.invoke.return_value.content = '{"sufficient":true,"ids":[1]}'
    service.generator.generate.return_value = dict(
        answer="draft", source_ids=[1], evidence=[dict(source_id=1, quote=quote)])
    result = graph.ask('"sample"')
    assert bool(result["sources"]) is accepted
    service.generator.generate.assert_called_once()
    service.retriever.search.assert_not_called()


def test_default_graph_does_not_assess(pair):
    service, _ = pair
    service.generator.generate.return_value = dict(answer="draft", source_ids=[], evidence=[])
    BibleRAGGraph(service).ask("query")
    service.generator.llm.invoke.assert_not_called()


def test_check_is_distinct_from_simulated_outcome():
    result = summarize({"a": "sufficient", "b": "insufficient", "c": "invalid"},
                       {"a": (True, False), "b": (False, True), "c": (True, True)})
    assert result["gate"]["tp"] == 1
    assert result["simulated"]["tp"] == 0
    assert result["blocked_excess"] == ["b"]
    assert result["blocked_correct_decisions"] == ["c"]
