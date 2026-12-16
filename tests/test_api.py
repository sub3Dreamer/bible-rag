from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.rag.generator import InvalidGeneration
from scripts.check_api import LocalSocketAudit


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


@pytest.mark.parametrize("path", ["/v1/search", "/v1/ask", "/v1/ask/stream", "/v1/metrics"])
@pytest.mark.parametrize("origin", ["https://other.invalid", "null", HOST + ":8080", "https://127.0.0.1"])
def test_foreign_origin_stops_before_backend(pair, path, origin):
    client, service = pair
    headers = {"Origin": origin}
    if path == "/v1/metrics":
        response = client.get(path, headers=headers)
    else:
        response = client.post(path, json={"question": "private"}, headers=headers)
    assert response.status_code == 403
    assert response.json() == {"code": "forbidden_origin"}
    assert response.headers["cache-control"] == "no-store"
    assert not service.mock_calls


def test_duplicate_origin_rejected(pair):
    client, service = pair
    response = client.get("/v1/metrics", headers=[("Origin", HOST), ("Origin", HOST)])
    assert response.status_code == 403
    assert not service.mock_calls


@pytest.mark.parametrize("origin", [HOST, "http://localhost:8000"])
def test_same_origin_browser_and_security_headers(pair, origin):
    client, _ = pair
    response = client.post(origin + "/v1/ask", headers={"Origin": origin},
                           json={"question": "private"})
    assert response.status_code == 200
    for result in (response, client.get("/"), client.get("/assets/app.js"),
                   client.get("/v1/metrics"), client.post("/v1/ask", json={})):
        assert result.headers["x-content-type-options"] == "nosniff"
        assert result.headers["cross-origin-resource-policy"] == "same-origin"
        assert result.headers["cache-control"] == "no-store"
        assert "access-control-allow-origin" not in result.headers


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
    assert set(paths) == {"/v1/search", "/v1/ask", "/v1/ask/stream", "/v1/metrics"}
    assert "text/event-stream" in paths["/v1/ask/stream"]["post"]["responses"]["200"]["content"]


def test_local_web_entrypoint(pair):
    client, service = pair
    page = client.get("/")
    assert page.status_code == 200 and 'lang="ko"' in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]
    for path in ("/assets/style.css", "/assets/app.js"):
        assert path in page.text
        assert client.get(path).status_code == 200
    assert client.get("/assets/%2e%2e/index.html").status_code == 404
    assert client.get("/assets/main.py").status_code == 404
    service.ask.assert_not_called()


def test_metrics_exclude_unknown_paths_and_request_content(pair):
    client, _ = pair
    client.post("/v1/ask", json={"question": "private question"})
    client.get("/private")
    client.post("/v1/search", json={"question": " "})
    result = client.get("/v1/metrics")
    assert "private" not in result.text
    rows = result.json()["requests"]
    assert {(r["path"], r["status"]) for r in rows} == {("/v1/ask", 200), ("/v1/search", 422)}
    assert all(r["mean_ms"] >= 0 for r in rows)


@pytest.mark.parametrize("event,args", [
    ("socket.connect", (None, ("192.0.2.1", 80))),
    ("socket.sendto", (None, ("2001:db8::1", 123))),
    ("socket.getaddrinfo", ("example.invalid", 443)),
])
def test_network_check_rejects_nonlocal_attempts(event, args):
    audit = LocalSocketAudit()
    audit("socket.connect", (None, ("127.0.0.1", 11434)))
    with pytest.raises(PermissionError):
        audit(event, args)
    assert audit.counts == {"socket.connect": 1, "blocked": 1}
