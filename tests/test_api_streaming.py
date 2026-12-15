import asyncio
import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.api.runtime import LocalRuntime
from app.api.schemas import Query
from app.api.streaming import answer_events
from app.rag.generator import InvalidGeneration
from app.rag.service import BibleRAG


PATH = "/v1/ask/stream"
QUERY = {"question": "private question"}
CHUNK = dict(chunk_id="a", book_id="X", book_name="sample", chapter=1,
             start_verse=1, end_verse=1, text="sample", internal="private")


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setattr("app.rag.service.HybridRetriever", Mock())
    monkeypatch.setattr("app.rag.service.BibleGenerator", Mock())
    rag = BibleRAG()
    rag.retriever.search.return_value = [CHUNK, dict(CHUNK, chunk_id="b", text="private")]
    rag.generator.generate.return_value = dict(
        answer="draft\n\nevent: error", source_ids=[1], evidence=[dict(source_id=1, quote="sample")])
    return rag


@pytest.fixture
def client(service):
    with TestClient(create_app(lambda: service), base_url="http://127.0.0.1") as http:
        yield http


def events(client):
    response = client.post(PATH, json=QUERY)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-store"
    assert "private" not in response.text
    return [(name[7:], json.loads(data[6:])) for name, data in
            (frame.split("\n") for frame in response.text.rstrip().split("\n\n"))]


@pytest.mark.parametrize("valid", [True, False])
def test_only_final_verified_response(client, service, valid):
    if not valid:
        service.generator.generate.return_value["evidence"][0]["quote"] = "wrong"
    frames = events(client)
    assert frames[:-1] == [("progress", {"stage": stage}) for stage in
                           ("searching", "generating", "verifying")]
    assert frames[-1] == ("result", client.post("/v1/ask", json=QUERY).json())
    assert ("draft" in frames[-1][1]["answer"]) == valid
    assert len(frames[-1][1]["sources"]) == int(valid)


def test_empty(client, service):
    service.retriever.search.return_value = []
    frames = events(client)
    assert len(frames) == 2 and frames[-1][1]["status"] == "no_results"
    service.generator.generate.assert_not_called()


@pytest.mark.parametrize("step,exc,code", [
    ("search", RuntimeError("private"), "internal_error"),
    ("generate", InvalidGeneration("private"), "invalid_generation"),
    ("generate", ConnectionError("private"), "backend_unavailable"),
    ("verify", RuntimeError("private"), "internal_error"),
])
def test_error_is_terminal(client, service, step, exc, code):
    if step == "verify":
        service.verified_response = Mock(side_effect=exc)
    elif step == "search":
        service.retriever.search.side_effect = exc
    else:
        service.generator.generate.side_effect = exc
    frames = events(client)
    assert frames[-1] == ("error", {"code": code})
    assert all(name == "progress" for name, _ in frames[:-1])
    assert "draft" not in str(frames)


def test_invalid_before_stream(client, service):
    response = client.post(PATH, json={"question": " "})
    assert response.status_code == 422 and response.json() == {"code": "invalid_request"}
    service.retriever.search.assert_not_called()


def test_metrics_include_terminal_errors_without_content(client, service):
    events(client)
    service.generator.generate.side_effect = ConnectionError("private detail")
    events(client)
    response = client.get("/v1/metrics")
    assert "private" not in response.text and "draft" not in response.text
    metrics = response.json()
    assert metrics["active"] == 0
    assert metrics["cache"] == {"hit": 1, "miss": 1}
    assert {row["outcome"] for row in metrics["requests"]} == {"answered", "backend_unavailable"}
    assert all(row["status"] == 200 and row["count"] == 1 for row in metrics["requests"])


def test_progress_precedes_work_and_can_stop(service):
    async def exercise():
        runtime = LocalRuntime()
        try:
            stream = answer_events(service, Query(**QUERY), runtime)
            assert "searching" in await anext(stream)
            service.retriever.search.assert_not_called()
            assert "generating" in await anext(stream)
            await stream.aclose()
            service.generator.generate.assert_not_called()
        finally:
            runtime.close()
    asyncio.run(exercise())
