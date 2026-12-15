from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.rag.generator import InvalidGeneration


HOST = "http://127.0.0.1"
CHUNK = dict(chunk_id="a", book_id="X", book_name="sample", chapter=1,
             start_verse=1, end_verse=5, text="allowed", internal="private")


@pytest.fixture
def pair():
    factory = Mock()
    service = factory.return_value
    service.retriever.search.return_value = [CHUNK]
    service.ask.return_value = dict(answer="verified", sources=[dict(chunk_id="a")],
                                    retrieved_chunks=[CHUNK, dict(CHUNK, chunk_id="b", text="private")])
    with TestClient(create_app(factory), base_url=HOST) as client:
        yield client, service
    factory.assert_called_once_with()


def test_search_defaults_and_metadata(pair):
    client, service = pair
    result = client.post("/v1/search", json={"question": "  query  "})
    assert result.status_code == 200
    assert result.json()["results"][0]["chunk_id"] == "a"
    assert result.headers["cache-control"] == "no-store"
    assert "private" not in result.text
    service.retriever.search.assert_called_once_with(question="query", translation_id="krv", k=5)
    service.ask.assert_not_called()


def test_ask_only_cited_sources(pair):
    client, service = pair
    response = client.post("/v1/ask", json={"question": "private query", "k": 2})
    assert response.status_code == 200 and "private" not in response.text
    assert response.json()["status"] == "answered"
    assert len(response.json()["sources"]) == 1
    assert not response.cookies
    service.ask.assert_called_once_with(question="private query", translation_id="krv", k=2)


@pytest.mark.parametrize("chunks,status", [([], "no_results"), ([CHUNK], "abstained")])
def test_abstain(pair, chunks, status):
    client, service = pair
    service.ask.return_value = dict(answer="unavailable", sources=[], retrieved_chunks=chunks)
    assert client.post("/v1/ask", json={"question": "query"}).json() == dict(
        status=status, answer="unavailable", sources=[])


@pytest.mark.parametrize("payload", [
    dict(question="  "), dict(question="x"*1001), dict(k=True), dict(k=0), dict(k=21),
    dict(k="5"), dict(translation_id="other"), dict(session_id="private"),
])
def test_reject_input_without_echo(pair, payload):
    client, service = pair
    response = client.post("/v1/ask", json={"question": "private", **payload})
    assert response.status_code == 422
    assert response.json() == {"code": "invalid_request"}
    service.ask.assert_not_called()


@pytest.mark.parametrize("error,code", [
    (InvalidGeneration("private"), 502), (ConnectionError("private"), 503),
    (RuntimeError("private"), 500),
])
def test_redact_errors(pair, error, code):
    client, service = pair
    service.ask.side_effect = error
    response = client.post("/v1/ask", json={"question": "private"})
    assert response.status_code == code and "private" not in response.text
    assert response.headers["cache-control"] == "no-store"


def test_unknown_source_fails_closed(pair):
    client, service = pair
    service.ask.return_value["sources"] = [{"chunk_id": "outside"}]
    response = client.post("/v1/ask", json={"question": "query"})
    assert response.status_code == 500 and "verified" not in response.text


def test_host_and_schema(pair):
    client, _ = pair
    assert client.get("/openapi.json", headers={"host": "other.invalid"}).status_code == 400
    paths = client.get("/openapi.json").json()["paths"]
    assert set(paths) == {"/v1/search", "/v1/ask", "/v1/ask/stream"}
    assert "text/event-stream" in paths["/v1/ask/stream"]["post"]["responses"]["200"]["content"]
