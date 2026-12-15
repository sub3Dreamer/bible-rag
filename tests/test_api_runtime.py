from threading import Event
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.api.runtime import LocalRuntime


HOST = "http://127.0.0.1"


def test_search_cache_normalizes_and_expires(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("app.api.runtime.monotonic", lambda: clock[0])
    service = Mock()
    service.retriever.search.return_value = []
    api = create_app(lambda: service, runtime_factory=lambda: LocalRuntime(cache_size=2, cache_ttl=10))
    with TestClient(api, base_url=HOST) as client:
        def search(question, k=5):
            return client.post("/v1/search", json={"question": question, "k": k})

        assert search(" test ").json() == search("test").json() == {"results": []}
        assert service.retriever.search.call_count == 1
        search("test", 1)
        search("test")
        search("other")
        search("test", 1)
        assert service.retriever.search.call_count == 4
        clock[0] += 10
        search("test", 1)
        assert service.retriever.search.call_count == 5


@pytest.mark.parametrize("stream", [False, True])
def test_timeout_retains_slot_until_worker_finishes(stream):
    started, release = Event(), Event()
    service = Mock()
    service.retriever.search.return_value = [{"chunk_id": "a"}]

    def slow(*args, **kwargs):
        started.set()
        if not release.wait(5):
            raise AssertionError("Worker was not released")
        return {"answer": "late draft", "sources": [], "retrieved_chunks": []}

    service.ask.side_effect = slow
    service.generate_answer.side_effect = slow
    api = create_app(lambda: service, runtime_factory=lambda: LocalRuntime(timeout=0.2))
    with TestClient(api, base_url=HOST) as client:
        try:
            path = "/v1/ask/stream" if stream else "/v1/ask"
            response = client.post(path, json={"question": "test"})
            assert started.is_set()
            if stream:
                assert response.status_code == 200
                assert 'event: error\ndata: {"code": "request_timeout"}' in response.text
                assert "event: result" not in response.text
            else:
                assert response.status_code == 504
                assert response.json() == {"code": "request_timeout"}
            assert "late draft" not in response.text
            busy = client.post("/v1/search", json={"question": "different"})
            assert busy.status_code == 503 and busy.json() == {"code": "backend_busy"}
            service.verified_response.assert_not_called()
        finally:
            release.set()
        api.state.runtime.executor.shutdown(wait=True)
        assert api.state.runtime.active.done()
