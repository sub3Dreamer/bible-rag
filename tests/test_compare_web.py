from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.rag.domain_metadata import PassageRange
from scripts.compare_web import ComparisonIndex, create_comparison_app

HOST = "http://127.0.0.1"


def test_comparison_model_is_server_selected(monkeypatch):
    service = Mock()
    monkeypatch.setattr("scripts.compare_web.local_service", service)
    with TestClient(create_comparison_app(mapping_factory=Mock(), model_name="qwen3.5:4b"),
                    base_url=HOST):
        service.assert_called_once_with(model_name="qwen3.5:4b")


def row(n):
    return dict(chunk_id=str(n), book_id="TST", book_name="sample", translation_id="krv",
                chapter=1, start_verse=n, end_verse=n+4, text="fixture", private="hidden")


def entry(key, title, status):
    return SimpleNamespace(event_id=key, title=title, aliases=(), event_type="parable",
                           review_status=status, passage_ranges=(
                               PassageRange(book_id="TST", chapter=1, start_verse=5, end_verse=6),))


@pytest.fixture
def pair():
    service = Mock()
    service.retriever.search.return_value = [row(11)]
    service.retriever.candidate_k = 50
    service.retriever.rrf_k = 10
    service.retriever.dense_retriever.search.return_value = [row(11)]
    service.retriever.bm25_retriever.search.return_value = [row(1)]
    approved = entry("a", "기존 항목", "reviewed")
    draft = entry("b", "샘플의 비유", "draft")
    indices = {flag: ComparisonIndex([approved], [draft] if flag else [], [row(1), row(6)])
               for flag in (False, True)}
    with TestClient(create_comparison_app(lambda: service, lambda _: indices), base_url=HOST) as client:
        yield client, service
    service.ask.assert_not_called()


def test_default_server_isolated():
    with TestClient(create_app(Mock()), base_url=HOST) as client:
        assert 'id="comparison"' not in client.get("/").text
        assert client.post("/v1/compare", json={}).status_code == 404
        assert client.post("/v1/experiment/ask", json={}).status_code == 404


def test_compare_opt_in_and_cache_isolation(pair):
    client, service = pair
    assert 'id="comparison"' in client.get("/").text
    args = dict(question="샘플 비유를 알려 주세요", strategy="route")
    for flag in (True, False, True):
        data = args | ({} if flag else dict(include_drafts=False))
        result = client.post("/v1/compare", json=data).json()
        assert result["draft_match"] == result["matched"] == result["applied"] == flag
        assert "hidden" not in str(result)
        assert [r["chunk_id"] for r in result["experiment"]] == (["1", "6"] if flag else ["11"])
    assert not client.app.state.runtime.cache
    assert client.post("/v1/search", json=dict(question=args["question"])).json()["results"] == result["baseline"]
    for url in ("/v1/search", "/v1/ask", "/v1/ask/stream"):
        assert client.post(url, json=dict(question="x", include_drafts=True)).status_code == 422


@pytest.mark.parametrize("scope,expected", [(True, ["1", "6"]), (False, ["11"])])
def test_experiment_answer_uses_selected_chunks(pair, scope, expected):
    client, service = pair
    def answer(question, chunks, draft):
        return dict(answer="verified", sources=[chunks[0]], retrieved_chunks=chunks)
    service.verified_response.side_effect = answer
    query = dict(question="샘플 비유를 알려주세요", strategy="route")
    if not scope:
        query["include_drafts"] = False
    data = client.post("/v1/experiment/ask", json=query).json()
    assert [r["chunk_id"] for r in data["retrieved"]] == expected
    assert [r["chunk_id"] for r in data["verified"]["sources"]] == expected[:1]
    assert data["draft_match"] == data["applied"] == scope
    assert "hidden" not in str(data)
    assert not client.app.state.runtime.cache


def test_experiment_invalid_quote_hidden(pair):
    from app.rag.service import BibleRAG
    client, service = pair
    rag = object.__new__(BibleRAG)
    rag.generator = Mock()
    rag.generator.generate.return_value = dict(answer="private draft", source_ids=[1],
        evidence=[dict(source_id=1, quote="not in source")])
    service.generate_answer.side_effect = rag.generate_answer
    service.verified_response.side_effect = rag.verified_response
    response = client.post("/v1/experiment/ask", json=dict(question="샘플 비유", strategy="route"))
    assert response.json()["verified"]["status"] == "abstained"
    assert response.json()["reason"] == "citation_rejected"
    assert response.json()["verified"]["sources"] == []
    assert "private draft" not in response.text
    context = rag.generator.generate.call_args.kwargs["context"]
    assert "fixture" in context and "샘플" not in context


def test_no_citations_and_empty_search(pair):
    client, service = pair
    service.generate_answer.return_value = dict(source_ids=[])
    service.verified_response.return_value = dict(answer="hold", sources=[], retrieved_chunks=[row(11)])
    args = dict(question="unknown", strategy="route")
    assert client.post("/v1/experiment/ask", json=args).json()["reason"] == "no_citations"
    service.retriever.search.return_value = []
    service.answer_from_chunks.return_value = dict(answer="empty", sources=[], retrieved_chunks=[])
    data = client.post("/v1/experiment/ask", json=args).json()
    assert data["verified"]["status"] == "no_results" and not data["reason"]
    service.generate_answer.assert_called_once()


def test_experiment_security(pair):
    client, service = pair
    path = "/v1/experiment/ask"
    args = dict(question="test", strategy="route")
    assert client.post(path, json=args, headers={"Origin": "https://invalid.test"}).status_code == 403
    assert client.post(path, json=args | dict(chunks=[row(1)])).status_code == 422
    service.answer_from_chunks.assert_not_called()
    service.generate_answer.assert_not_called()


def test_event_context_guard_and_generation(pair, monkeypatch):
    from app.rag.event_context import EventContext
    client, service = pair
    args = dict(question="기존 항목", strategy="route", event_context=True, k=1)
    restore = Mock(return_value=EventContext("over_budget", [], 2049))
    monkeypatch.setattr("scripts.compare_web.restore_event", restore)
    response = client.post("/v1/experiment/ask", json=args).json()
    assert response["verified"]["status"] == "abstained"
    assert response["context_status"] == "over_budget"
    service.generate_answer.assert_not_called()
    exact = dict(row(1), start_verse=5, end_verse=6, chunk_id="krv:TST:1:5-6",
                 source_chunk_ids=["1", "6"])
    restore.return_value = EventContext("restored", [exact], 24)
    service.verified_response.return_value = dict(answer="ok", sources=[exact], retrieved_chunks=[exact])
    response = client.post("/v1/experiment/ask", json=args).json()
    service.generate_answer.assert_called_once_with("기존 항목", [exact])
    assert response["verified"]["sources"][0]["chunk_id"] == exact["chunk_id"]
    assert response["retrieved"][0]["chunk_id"] == "1"
    assert response["restored"][0]["source_chunk_ids"] == ["1", "6"]


@pytest.mark.parametrize("mode", ["route", "rrf", "weighted", "expand"])
def test_approved_comparison(pair, mode):
    client, _ = pair
    result = client.post("/v1/compare", json=dict(question="기존 항목", strategy=mode, k=1)).json()
    assert result["matched"] and not result["draft_match"]
    assert result["applied"] == (mode != "expand")
    assert len(result["experiment"]) == 1


def test_reject_invalid_comparison(pair):
    client, service = pair
    args = dict(question="private", strategy="route")
    assert client.post("/v1/compare", json=args, headers={"Origin": "https://invalid.test"}).status_code == 403
    for fields in (dict(strategy="invalid"), dict(include_drafts="true"), dict(k=100)):
        assert client.post("/v1/compare", json=args | fields).status_code == 422
    service.retriever.search.assert_not_called()


def test_ambiguity_and_rejection():
    approved = entry("a", "샘플 비유", "reviewed")
    draft = entry("b", "샘플의 비유", "draft")
    assert ComparisonIndex([approved], [draft], [row(1), row(6)]).match("샘플 비유") is None
    with pytest.raises(ValueError):
        ComparisonIndex([approved], [entry("c", "제외", "rejected")], [])


def test_reference_ignores_event_context(pair, monkeypatch):
    client, service = pair
    service.retriever.bm25_retriever.chunks = [row(1), row(6), row(11)]
    hint = Mock(return_value=("", dict(book="TST", chapter=1, start=5, end=6), True))
    monkeypatch.setattr("scripts.compare_web.expand", hint)
    args = dict(question="기존 항목", strategy="reference", event_context=True, k=2)
    result = client.post("/v1/compare", json=args).json()
    assert result["hint_label"] == "sample 1:5–6"
    assert result["hint_status"] == "applied" and not result["matched"]
    assert result["catalog_size"] == 0 and not result["restored"]
    assert [c["chunk_id"] for c in result["experiment"]] == ["1", "6"]
    assert result["baseline"][0]["chunk_id"] == "11"
    assert hint.call_args.args == ("기존 항목", ["TST"], True)
    service.generate_answer.return_value = {"source_ids": [1]}
    service.verified_response.return_value = dict(answer="abstain", sources=[], retrieved_chunks=[row(1), row(6)])
    response = client.post("/v1/experiment/ask", json=args).json()
    assert response["reason"] == "citation_rejected"
    assert response["verified"]["sources"] == []
    assert service.generate_answer.call_args.args[1] == [row(1), row(6)]


@pytest.mark.parametrize("status", ["missing", "invalid", "unavailable"])
def test_reference_fallback(pair, monkeypatch, status):
    client, service = pair
    service.retriever.bm25_retriever.chunks = [row(1)]
    hint = Mock(return_value=("", None if status == "missing" else {}, True))
    if status == "unavailable":
        hint.side_effect = TimeoutError()
    monkeypatch.setattr("scripts.compare_web.expand", hint)
    result = client.post("/v1/compare", json=dict(question="x", strategy="reference")).json()
    assert result["baseline"] == result["experiment"]
    assert not result["applied"] and result["hint_status"] == status


@pytest.mark.parametrize("mode", ["auto", "route"])
def test_restore_required_on_auto_match(pair, monkeypatch, mode):
    from app.rag.event_context import EventContext
    client, service = pair
    hint = Mock(side_effect=AssertionError("unexpected inference"))
    monkeypatch.setattr("scripts.compare_web.expand", hint)
    restore = Mock(return_value=EventContext("over_budget", [], 2100))
    monkeypatch.setattr("scripts.compare_web.restore_event", restore)
    args = dict(question="기존 항목", strategy=mode)
    if mode == "route":
        args["event_context"] = True
    result = client.post("/v1/experiment/ask", json=args).json()
    assert result["auto_route"] == ("weighted" if mode == "auto" else None)
    assert result["verified"]["status"] == "abstained"
    assert result["context_status"] == "over_budget"
    hint.assert_not_called()
    service.generate_answer.assert_not_called()


def test_auto_scope_and_fallback(pair, monkeypatch):
    client, service = pair
    service.retriever.bm25_retriever.chunks = [row(1), row(6)]
    hint = Mock(return_value=("", dict(book="TST", chapter=1, start=6, end=7), True))
    monkeypatch.setattr("scripts.compare_web.expand", hint)
    args = dict(question="샘플 비유", event_context=False)
    expected = client.post("/v1/compare", json=dict(args, strategy="weighted")).json()
    args["strategy"] = "auto"
    result = client.post("/v1/compare", json=args).json()
    assert result["auto_route"] == "weighted" and result["draft_match"]
    assert result["experiment"] == expected["experiment"]
    assert result["context_status"] == "original"
    hint.assert_not_called()
    args["include_drafts"] = False
    result = client.post("/v1/compare", json=args).json()
    assert result["auto_route"] == "reference" and not result["matched"]
    assert result["experiment"][0]["chunk_id"] == "6"
    assert result["catalog_size"] == 1
    hint.side_effect = TimeoutError()
    result = client.post("/v1/compare", json=args).json()
    assert result["auto_route"] == "hybrid" and result["hint_status"] == "unavailable"
    assert result["experiment"] == result["baseline"]
