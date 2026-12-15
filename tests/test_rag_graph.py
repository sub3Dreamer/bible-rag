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


@pytest.fixture
def routed(pair):
    service, _ = pair
    lexical = service.retriever.bm25_retriever
    lexical.chunks = [dict(chunk_id="ref", book_name="가상서", chapter=1,
                           start_verse=1, end_verse=5, translation_id="krv", text="sample")]
    service.generator.generate.return_value = dict(
        answer="draft", source_ids=[1], evidence=[dict(source_id=1, quote="sample")]
    )
    graph = BibleRAGGraph(service, routing=True)
    graph.router.lookup = Mock(return_value=lexical.chunks[0])
    return service, graph, lexical


def test_route_reference_then_hybrid(routed):
    service, graph, lexical = routed
    assert graph.ask("가상서 1:3")["sources"][0]["chunk_id"] == "ref"
    graph.router.lookup.assert_called_once_with(lexical.chunks[0])
    lexical.search.assert_not_called()
    service.retriever.search.assert_not_called()
    assert graph.ask("query")["sources"][0]["chunk_id"] == "a"
    service.retriever.search.assert_called_once_with("query", translation_id="krv", k=5)


def test_quote_preserves_question_and_verifies(routed):
    service, graph, lexical = routed
    lexical.search.return_value = [dict(chunk_id="quote", text="other")]
    question = "“가나다라” 찾아줘"
    result = graph.ask(question, "other", 2)
    lexical.search.assert_called_once_with("가나다라", translation_id="other", k=2)
    service.retriever.search.assert_not_called()
    assert service.generator.generate.call_args.kwargs["question"] == question
    assert result["sources"] == [] and result["answer"] != "draft"
    assert "plan" not in result and "route" not in result


@pytest.mark.parametrize("question", ["가상서 1:3", "“가나다라” 찾아줘"])
def test_special_route_miss_falls_back_once(routed, question):
    service, graph, lexical = routed
    graph.router.lookup.return_value = None
    lexical.search.return_value = []
    service.retriever.search.return_value = []
    assert graph.ask(question, k=2)["sources"] == []
    service.retriever.search.assert_called_once_with(question, translation_id="krv", k=2)
    service.generator.generate.assert_not_called()


def test_reference_does_not_cross_translation(routed):
    service, graph, _ = routed
    graph.ask("가상서 1:3", "other")
    graph.router.lookup.assert_not_called()
    service.retriever.search.assert_called_once_with("가상서 1:3", translation_id="other", k=5)
