"""Run local ASGI smoke checks. Print only IDs, statuses and counts."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
import os
import sys
from collections import Counter
from ipaddress import ip_address


class LocalSocketAudit:
    def __init__(self):
        self.counts = Counter()

    def __call__(self, event, args):
        if event in ("socket.connect", "socket.sendto", "socket.sendmsg"):
            address = args[1]
            if not isinstance(address, tuple):
                return
            host = address[0]
        elif event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"):
            host = args[0]
        else:
            return
        try:
            local = ip_address(host).is_loopback
        except ValueError:
            local = False
        if not local:
            self.counts["blocked"] += 1
            raise PermissionError("Non-loopback network attempt")
        self.counts[event] += 1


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
            stream = client.post("/v1/ask/stream", json=data)
            frames = stream.text.strip().split("\n\n")
            if stream.status_code != 200 or len(frames) != 4:
                raise ValueError("Unexpected stream")
            for frame, stage in zip(frames[:3], ("searching", "generating", "verifying")):
                name, payload = frame.split("\n")
                if name != "event: progress" or json.loads(payload.removeprefix("data: ")) != {"stage": stage}:
                    raise ValueError("Unexpected progress")
            name, payload = frames[-1].split("\n")
            final = json.loads(payload.removeprefix("data: "))
            if (name != "event: result" or final["status"] != body["status"]
                    or any(s not in results for s in final["sources"])
                    or bool(final["sources"]) != (final["status"] == "answered")
                    or (not cases[key]["answerable"] and final["sources"])):
                raise ValueError("Unexpected stream result")
        metrics = client.get("/v1/metrics").json()
        if (metrics["active"] or sum(r["count"] for r in metrics["requests"]) != 6
                or metrics["cache"] != {"hit": 2, "miss": 2}):
            raise ValueError("Unexpected metrics")
    return checks, metrics["cache"]


if __name__ == "__main__":
    audit = LocalSocketAudit()
    sys.addaudithook(audit)
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            checks, cache = check()
            if audit.counts["blocked"] or not audit.counts["socket.connect"]:
                raise RuntimeError("Socket audit failed")
    except Exception as exc:
        raise SystemExit(f"API check failed ({type(exc).__name__}) {audit.counts}") from None
    print(checks, cache, audit.counts)
