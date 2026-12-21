"""Local Windows Chrome smoke test. Requires websocket-client and running Ollama."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

from scripts.check_api import LocalSocketAudit


def wait_for(predicate, timeout=15):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.1)
    raise TimeoutError


@contextmanager
def backend(application=None):
    import uvicorn
    from app.api.main import app

    server = uvicorn.Server(uvicorn.Config(
        application if application is not None else app, host="127.0.0.1", port=0, access_log=False, log_config=None,
    ))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        wait_for(lambda: server.started or not thread.is_alive(), 120)
        if not server.started:
            raise RuntimeError
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(40)
        if thread.is_alive():
            raise TimeoutError


def command(ws, method, **params):
    # One outstanding DevTools request per connection. Ignore unsolicited events.
    ws.send(json.dumps(dict(id=1, method=method, params=params)))
    while True:
        reply = json.loads(ws.recv())
        if reply.get("id") == 1:
            return reply["result"]


@contextmanager
def chrome(client, url):
    import websocket

    exe = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as profile:
        process = subprocess.Popen([
            str(exe), "--headless", "--disable-background-networking", "--disable-sync",
            "--no-first-run", "--no-default-browser-check", "--no-proxy-server",
            "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
            "--remote-debugging-port=0", f"--user-data-dir={profile}", "about:blank",
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ws = None
        try:
            marker = Path(profile) / "DevToolsActivePort"
            wait_for(lambda: marker.exists() or process.poll() is not None)
            port = int(marker.read_text().splitlines()[0])
            tabs = client.get(f"http://127.0.0.1:{port}/json/list").json()
            tab = next(t for t in tabs if t["type"] == "page")
            ws = websocket.create_connection(
                f"ws://127.0.0.1:{port}/devtools/page/{tab['id']}",
                suppress_origin=True, timeout=10, http_no_proxy=["127.0.0.1"],
            )
            command(ws, "Page.navigate", url=url)

            def evaluate(expression):
                result = command(ws, "Runtime.evaluate", expression=expression, returnByValue=True)
                return result["result"]["value"]

            yield evaluate
        finally:
            if ws:
                try:
                    ws.send(json.dumps(dict(id=2, method="Browser.close")))
                    process.wait(10)
                except (OSError, subprocess.TimeoutExpired, websocket.WebSocketException):
                    pass
                finally:
                    ws.close()
            if process.poll() is None:
                process.terminate()
                process.wait(10)


def exercise(js, cases, report):
    report.append("page")
    wait_for(lambda: js("document.readyState === 'complete' && !!document.querySelector('#question')"))
    for key, action, expected in [
        ("q003", "search", "검색 결과 5건"),
        ("q003", "ask", "인용 구절"),
        ("q025", "ask", "답변 보류"),
    ]:
        report.append((key, action))
        before = js("document.querySelectorAll('#history article').length")
        query = json.dumps(cases[key]["question"])
        if not js(f"""
            document.querySelector('#question').value = {query};
            document.querySelector('button[value={action}]').click();
            document.querySelector('form').getAttribute('aria-busy') === 'true'
        """):
            raise RuntimeError
        wait_for(lambda: js("document.querySelector('form').getAttribute('aria-busy') === 'false'"), 45)
        if not js(f"""
            document.querySelectorAll('#history article').length === {before + 1}
            && document.querySelector('#history article:last-child h3')?.textContent === '{expected}'
            && !document.querySelector('form button:disabled')
        """):
            raise ValueError
        links = js("document.querySelectorAll('#history article:last-child a').length")
        report.append(links)
        if action == "search":
            if links != 5:
                raise ValueError
        elif bool(links) != cases[key]["answerable"] or not js(
            "!!document.querySelector('#history article:last-child p').textContent.trim()"
        ):
            raise ValueError
        if links:
            if not js("""
                document.querySelector('#history article:last-child a').click();
                document.querySelector('dialog').open && !!document.querySelector('#verse-text').textContent
            """):
                raise ValueError
            js("document.querySelector('#close-viewer').click(); true")
            wait_for(lambda: js("!document.querySelector('dialog').open && document.activeElement.matches('#history article:last-child a')"))


def check(report):
    import httpx
    from app.ingestion.loader import load_jsonl
    from scripts.evaluate_retriever_comparison import BASE_HASH, DATASET

    if hashlib.sha256(DATASET.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError
    cases = {q["id"]: q for q in load_jsonl(str(DATASET)) if q["split"] == "dev"}
    report.append("startup")
    with backend() as url, httpx.Client(trust_env=False) as client:
        report.append("http")
        client.get(url).raise_for_status()
        report.append("chrome")
        with chrome(client, url) as js:
            exercise(js, cases, report)
        metrics = client.get(url + "/v1/metrics").json()
        if sum(r["count"] for r in metrics["requests"]) != 3:
            raise ValueError


if __name__ == "__main__":
    audit = LocalSocketAudit()
    sys.addaudithook(audit)
    report = []
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            check(report)
            if audit.counts["blocked"]:
                raise PermissionError
    except Exception as exc:
        raise SystemExit(f"E2E failed ({type(exc).__name__}) {report} {audit.counts}") from None
    print("E2E passed", report, audit.counts)
