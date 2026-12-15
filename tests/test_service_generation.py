import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.rag.service import BibleRAG


@pytest.fixture
def service(monkeypatch):
    hybrid = Mock()
    monkeypatch.setattr("app.rag.service.HybridRetriever", hybrid)
    rag = BibleRAG()
    hybrid.assert_called_once_with(dense_backend="exact", candidate_k=50, rrf_k=10)
    rag.retriever.search.return_value = [
        dict(chunk_id="a", text="sample\none"), dict(chunk_id="b", text="second")
    ]
    rag.generator.chain = Mock()
    return rag


def respond(service, ids, pairs, answer="synthetic"):
    payload = dict(answer=answer, source_ids=ids,
                   evidence=[dict(source_id=i, quote=q) for i, q in pairs])
    service.generator.chain.invoke.return_value = SimpleNamespace(content=json.dumps(payload))
    return service.ask("query")


def test_success_and_no_output(service, capsys):
    result = respond(service, [2, 1, 2], [(1, "sample one"), (2, "second")])
    assert result["answer"] == "synthetic"
    assert [s["chunk_id"] for s in result["sources"]] == ["b", "a"]
    service.retriever.search.assert_called_once_with(question="query", translation_id="krv", k=5)
    context = service.generator.chain.invoke.call_args.args[0]["context"]
    assert "[자료 1]" in context and "[자료 2]" in context
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("ids,pairs", [
    ([], []), ([1], [(1, "invented")]), ([1, 2], [(1, "sample")]),
    ([1], [(1, "sample"), (2, "second")]), ([0], [(0, "sample")]),
    ([3], [(3, "sample")]), ([1], [(1, "sample"), (1, "wrong")]),
])
def test_abstain(service, ids, pairs):
    result = respond(service, ids, pairs)
    assert result["sources"] == []
    assert result["answer"] == "제공된 자료에서 답을 확인할 수 없습니다."


@pytest.mark.parametrize("ids,pairs,answer", [
    ([True], [(1, "sample")], "test"), ([1], [(True, "sample")], "test"),
    ([1], [(1, " ")], "test"), ([1], [(1, "sample")], " "),
])
def test_bad_schema(service, ids, pairs, answer):
    with pytest.raises(ValueError):
        respond(service, ids, pairs, answer)


def test_empty(service):
    service.retriever.search.return_value = []
    assert service.ask("query")["sources"] == []
    service.generator.chain.invoke.assert_not_called()


def test_malformed(service):
    service.generator.chain.invoke.return_value = SimpleNamespace(content="{")
    with pytest.raises(json.JSONDecodeError):
        service.ask("query")
