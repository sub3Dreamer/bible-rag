from unittest.mock import Mock, call

import pytest

from app.rag.graph import BibleRAGGraph
from app.rag.service import BibleRAG


@pytest.fixture
def pair(monkeypatch):
    monkeypatch.setattr("app.rag.service.HybridRetriever", Mock())
    monkeypatch.setattr("app.rag.service.BibleGenerator", Mock())
    service = BibleRAG()
    service.retriever.search.return_value = [dict(chunk_id="a", text="sample")]
    return service, BibleRAGGraph(service)


@pytest.mark.parametrize("ids,quote", [([1], "sample"), ([1], "missing"), ([], None)])
def test_matches_service(pair, ids, quote, capsys):
    service, graph = pair
    service.generator.generate.return_value = dict(
        answer="draft", source_ids=ids,
        evidence=[dict(source_id=1, quote=quote)] if quote else [],
    )
    assert graph.ask("query") == service.ask("query")
    assert service.retriever.search.call_args_list == [
        call(question="query", translation_id="krv", k=5)
    ] * 2
    calls = service.generator.generate.call_args_list
    assert len(calls) == 2 and calls[0] == calls[1]
    assert not capsys.readouterr().out


def test_empty_after_success(pair):
    service, graph = pair
    service.generator.generate.return_value = dict(
        answer="draft", source_ids=[1], evidence=[dict(source_id=1, quote="sample")]
    )
    assert graph.ask("first")["sources"]
    service.retriever.search.return_value = []
    result = graph.ask("second", "other", 2)
    service.retriever.search.assert_called_with(question="second", translation_id="other", k=2)
    assert result == service.ask("second", "other", 2)
    service.generator.generate.assert_called_once()


@pytest.mark.parametrize("question,k", [(" ", 5), ("query", 0)])
def test_invalid_request(pair, question, k):
    service, graph = pair
    with pytest.raises(ValueError):
        graph.ask(question, k=k)
    service.retriever.search.assert_not_called()


def test_generation_error_propagates_once(pair):
    service, graph = pair
    service.generator.generate.side_effect = ValueError("invalid schema")
    with pytest.raises(ValueError, match="invalid schema"):
        graph.ask("query")
    service.generator.generate.assert_called_once()
