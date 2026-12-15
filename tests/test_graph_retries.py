from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.rag.generator import BibleGenerator, InvalidGeneration
from app.rag.graph import BibleRAGGraph
from app.rag.service import BibleRAG
from scripts.benchmark_retries import measure, summarize


YES = SimpleNamespace(content='{"sufficient":true,"ids":[1]}')
NO = SimpleNamespace(content='{"sufficient":false,"ids":[]}')
FIRST = dict(chunk_id="a", text="1. first")
SECOND = dict(chunk_id="b", text="1. second")


def draft(quote, source=1):
    return dict(answer="draft", source_ids=[source], evidence=[dict(source_id=source, quote=quote)])


@pytest.fixture
def pair(monkeypatch):
    monkeypatch.setattr("app.rag.service.HybridRetriever", Mock())
    monkeypatch.setattr("app.rag.service.BibleGenerator", Mock())
    service = BibleRAG()
    service.retriever.search.return_value = [FIRST]
    service.retriever.dense_retriever.search.return_value = [SECOND]
    service.generator.llm.invoke.return_value = YES
    return service, BibleRAGGraph(service, retry=True)


def test_both_limits_and_fresh_context(pair):
    service, graph = pair
    service.generator.llm.invoke.side_effect = [NO, YES]
    service.generator.generate.side_effect = [InvalidGeneration(), draft("second")]
    result = graph.ask("query", "other", 2)
    service.retriever.dense_retriever.search.assert_called_once_with(
        question="query", translation_id="other", k=2)
    assert result["sources"] == [SECOND]
    assert result["retrieved_chunks"] == [SECOND]
    assert service.generator.generate.call_count == 2
    assert service.generator.generate.call_args.kwargs["retry"]
    assert "first" not in service.generator.generate.call_args.kwargs["context"]


@pytest.mark.parametrize("chunks", [[], [FIRST], [SECOND]])
def test_end_when_insufficient_or_no_new_evidence(pair, chunks):
    service, graph = pair
    service.generator.llm.invoke.return_value = NO
    service.retriever.dense_retriever.search.return_value = chunks
    result = graph.ask("query")
    assert result == service.abstain("query", [SECOND] if chunks == [SECOND] else [FIRST])
    assert service.generator.llm.invoke.call_count == (2 if chunks == [SECOND] else 1)
    service.retriever.dense_retriever.search.assert_called_once()
    service.generator.generate.assert_not_called()


def test_invalid_gate_ends(pair):
    service, graph = pair
    service.generator.llm.invoke.return_value = SimpleNamespace(content="invalid")
    assert not graph.ask("query")["sources"]
    service.retriever.dense_retriever.search.assert_not_called()
    service.generator.generate.assert_not_called()


def test_explicit_abstention_ends(pair):
    service, graph = pair
    service.generator.generate.return_value = dict(answer="no", source_ids=[], evidence=[])
    assert not graph.ask("query")["sources"]
    service.generator.generate.assert_called_once()


@pytest.mark.parametrize("failure", [InvalidGeneration(), draft("wrong"), draft("first", 2)])
def test_second_failure_never_loops(pair, failure):
    service, graph = pair
    service.generator.generate.side_effect = [draft("first", 2), failure]
    assert not graph.ask("query")["sources"]
    assert service.generator.generate.call_count == 2


def test_transport_errors_are_not_schema_errors(pair):
    service, graph = pair
    service.generator.generate.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        graph.ask("query")
    service.generator.generate.assert_called_once()


def test_recovery_is_exclusive(pair):
    service, _ = pair
    service.retriever.search.return_value = [dict(FIRST, book_id="X", chapter=1,
                                                  start_verse=1, end_verse=1)]
    service.generator.llm.invoke.side_effect = [YES, SimpleNamespace(content='{"ids":[]}')]
    service.generator.generate.return_value = draft("wrong")
    graph = BibleRAGGraph(service, retry=True, recover_quotes=True)
    assert not graph.ask("query")["sources"]
    service.generator.generate.assert_called_once()


def test_routed_lexical_retries_hybrid_and_records_ids(pair):
    service, _ = pair
    lexical = service.retriever.bm25_retriever
    lexical.chunks = [dict(FIRST, book_name="X", chapter=1, translation_id="krv")]
    lexical.search.return_value = [SECOND]
    service.generator.llm.invoke.side_effect = [NO, YES]
    service.generator.generate.return_value = draft("first")
    graph = BibleRAGGraph(service, routing=True, retry=True)
    row = measure(graph, dict(question='"sample"', translation_id="krv", id="q", answerable=False))
    assert row["retrieve"] == ["b"] and row["search_again"] == ["a"]
    assert summarize([row])["retry_passed"]["search_again"] == ["q"]
    assert "sample" not in str(row) and "draft" not in str(row)
    service.retriever.dense_retriever.search.assert_not_called()


def test_retry_prompt_changes_and_schema_is_checked():
    generator = BibleGenerator()
    generator.chain = Mock()
    generator.chain.invoke.return_value = SimpleNamespace(content="{}")
    with pytest.raises(InvalidGeneration):
        generator.generate("query", "context", retry=True)
    assert generator.chain.invoke.call_args.args[0]["context"].startswith("context\n")


def test_reference_retries_hybrid(pair):
    service, _ = pair
    ref = dict(SECOND, book_name="가상서", chapter=1, translation_id="krv", start_verse=1, end_verse=1)
    service.retriever.bm25_retriever.chunks = [ref]
    graph = BibleRAGGraph(service, routing=True, retry=True)
    graph.router.lookup = Mock(return_value=ref)
    service.generator.llm.invoke.side_effect = [NO, YES]
    service.generator.generate.return_value = draft("first")
    assert graph.ask("가상서 1:1")["sources"] == [FIRST]
    graph.router.lookup.assert_called_once_with(ref)
    service.retriever.search.assert_called_once_with(question="가상서 1:1", translation_id="krv", k=5)
    service.retriever.dense_retriever.search.assert_not_called()
