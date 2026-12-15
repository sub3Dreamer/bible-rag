"""Run local ASGI smoke checks. Print only IDs, statuses and counts."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import os


def check():
    from fastapi.testclient import TestClient
    from app.api.main import app
    from app.ingestion.loader import load_jsonl
    from scripts.evaluate_retriever_comparison import BASE_HASH, DATASET

    if hashlib.sha256(DATASET.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("Dataset mismatch")
    cases = {q["id"]: q for q in load_jsonl(str(DATASET)) if q["split"] == "dev"}
    checks = []
    with TestClient(app, base_url="http://127.0.0.1") as client:
        for key in ("q003", "q025"):
            data = {"question": cases[key]["question"]}
            search = client.post("/v1/search", json=data)
            answer = client.post("/v1/ask", json=data)
            if (search.status_code, answer.status_code) != (200, 200):
                raise RuntimeError(f"HTTP {search.status_code}/{answer.status_code}")
            results = search.json()["results"]
            body = answer.json()
            if (len(results) != 5 or set(body) != {"status", "answer", "sources"}
                    or any(source not in results for source in body["sources"])
                    or bool(body["sources"]) != (body["status"] == "answered")):
                raise ValueError("Unexpected response")
            checks.append((key, len(results), body["status"], len(body["sources"])))
    return checks


if __name__ == "__main__":
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            checks = check()
    except Exception as exc:
        raise SystemExit(f"API check failed ({type(exc).__name__})") from None
    print(checks)
