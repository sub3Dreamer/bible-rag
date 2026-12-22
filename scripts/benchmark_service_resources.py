"""Measure the Windows local ASGI default path. Emit aggregate metrics only."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import mean
import subprocess
import sys
from threading import Event, Thread
from app.rag.model_config import DEFAULT_MODEL
from time import perf_counter
from unittest.mock import patch

from scripts.check_api import LocalSocketAudit

MIB = 1024 ** 2


def command(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL, timeout=5)


def resources():
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    sizes = json.loads(command(
        str(powershell), "-NoProfile", "-NonInteractive", "-Command",
        f"$p=Get-Process -Id {os.getpid()}; "
        "$o=Get-Process -Name 'ollama*' -ErrorAction SilentlyContinue; "
        "@{python=$p.WorkingSet64; ollama=($o | Measure-Object WorkingSet64 -Sum).Sum}"
        " | ConvertTo-Json -Compress",
    ))
    result = {f"{name}_working_set_mib": round(value / MIB, 1)
              for name, value in sizes.items()}
    try:
        gpu = command("nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits")
        for line in gpu.splitlines():
            index, used = line.split(",")
            result[f"gpu_{int(index)}_used_mib"] = int(used)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return result


def timing(values):
    from scripts.retrieval_evaluation_common import calculate_percentile

    return dict(n=len(values), mean=round(mean(values), 2),
                p50=round(calculate_percentile(values, 50), 2),
                p95=round(calculate_percentile(values, 95), 2))


def run():
    from fastapi.testclient import TestClient
    from app.api.main import create_app, local_service
    from app.ingestion.loader import load_jsonl
    from scripts.benchmark_generators import local_api
    from scripts.evaluate_retriever_comparison import BASE_HASH, DATASET

    if hashlib.sha256(DATASET.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("Dataset mismatch")
    dev = [q for q in load_jsonl(str(DATASET)) if q["split"] == "dev"]
    if len(dev) != 30 or sum(q["answerable"] for q in dev) != 28:
        raise ValueError("Cohort mismatch")
    first = next(q for q in dev if q["id"] == "q003")
    stages = {}
    model_load_ms = []

    def record(name, function):
        def wrapped(*args, **kwargs):
            start = perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                stages.setdefault(name, []).append((perf_counter() - start) * 1000)
        return wrapped

    def track_model_load(invoke):
        def wrapped(*args, **kwargs):
            response = invoke(*args, **kwargs)
            duration = response.response_metadata.get("load_duration")
            if isinstance(duration, (int, float)) and duration >= 0:
                model_load_ms.append(duration / 1_000_000)
            return response
        return wrapped

    def ask(client, item):
        start = perf_counter()
        response = client.post("/v1/ask", json=dict(question=item["question"],
                               translation_id=item["translation_id"]))
        elapsed = (perf_counter() - start) * 1000
        response.raise_for_status()
        status = response.json()["status"]
        if status not in ("answered", "abstained", "no_results"):
            raise ValueError("Unexpected answer status")
        return elapsed, status

    model = DEFAULT_MODEL

    def resident():
        return next((m for m in local_api("/api/ps")["models"] if m["name"] == model), None)

    baseline = resources()
    samples, failed = [], []
    stop = Event()

    def sample():
        while not stop.is_set():
            try:
                samples.append(resources())
            except (OSError, subprocess.SubprocessError, ValueError, TypeError):
                failed.append(1)
            stop.wait(1)

    worker = Thread(target=sample, daemon=True)
    worker.start()
    try:
        app = create_app(factory=record("startup", local_service))
        with TestClient(app, base_url="http://127.0.0.1") as client:
            service = app.state.service
            if service.generator.llm.model != model:
                raise ValueError("Unexpected default model")
            was_resident = resident() is not None
            chain = service.generator.chain
            with (patch.object(type(chain), "invoke", track_model_load(type(chain).invoke)),
                  patch.object(service.retriever, "search", record("search", service.retriever.search)),
                  patch.object(service, "generate_answer", record("generation", service.generate_answer)),
                  patch.object(service, "verified_response", record("verification", service.verified_response))):
                first_ms, first_status = ask(client, first)
                first_load = round(model_load_ms[0], 2) if model_load_ms else None
                model_load_ms.clear()
                first_stages = {key: round(values[0], 2) for key, values in stages.items()}
                stages.clear()
                loaded = resident()
                after_first = resources()
                results = [ask(client, first)]
                results.extend(ask(client, q) for q in dev if q["id"] != first["id"])
                after_dev = resources()
    finally:
        stop.set()
        worker.join()

    if loaded is None:
        raise RuntimeError("Missing model residency")
    snapshots = [after_first, after_dev, *samples]
    peaks = {key: max(s[key] for s in snapshots if key in s)
             for key in set().union(*snapshots)}
    return dict(python=platform.python_version(), ollama=local_api("/api/version")["version"],
                dataset_sha256=BASE_HASH, split="dev", model=model, digest=loaded["digest"],
                model_vram_mib=round(loaded["size_vram"] / MIB, 1),
                first_was_resident=was_resident, first_status=first_status,
                first_ollama_load_ms=first_load,
                first_ms=round(first_ms, 2), first_stages_ms=first_stages,
                warm_same_question_ms=round(results[0][0], 2),
                warm_ollama_load_ms=timing(model_load_ms) if model_load_ms else None,
                warm_ms={"ask": timing([ms for ms, _ in results]),
                         **{key: timing(values) for key, values in stages.items()}},
                statuses=Counter(status for _, status in results),
                resources=dict(baseline=baseline, after_first=after_first, after_dev=after_dev,
                               sampled_peak=peaks, samples=len(samples), failures=len(failed)))


if __name__ == "__main__":
    audit = LocalSocketAudit()
    sys.addaudithook(audit)
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            result = run()
            if audit.counts["blocked"]:
                raise PermissionError
    except Exception as exc:
        raise SystemExit(f"Resource benchmark failed ({type(exc).__name__})") from None
    print(json.dumps(result, allow_nan=False))
