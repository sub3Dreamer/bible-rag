"""Exercise bounded graph retries locally. Persist only IDs, metrics and branch outcomes."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import json
import os
import platform
from statistics import mean
from time import perf_counter

from langsmith import tracing_context

from app.rag.evaluator import evaluate_question
from scripts.benchmark_generators import BASE_HASH, MODELS, RESULTS, gold_for, local_api, prepare_dev
from scripts.retrieval_evaluation_common import calculate_percentile


def measure(graph, item):
    request = dict(question=item["question"], translation_id=item["translation_id"], k=5)
    row = dict(id=item["id"], answerable=item["answerable"], nodes=[], decisions=[])
    start = perf_counter()
    with tracing_context(enabled=False, parent=False):
        for update in graph._graph.stream(request, stream_mode="updates"):
            for node, values in update.items():
                row["nodes"].append(node)
                if node in ("retrieve", "search_again"):
                    chunks = values["chunks"]
                    row[node] = [c["chunk_id"] for c in chunks]
                    if chunks and item["answerable"]:
                        row[node + "_gold"] = evaluate_question(chunks, **gold_for(item))
                if "decision" in values:
                    row["decisions"].append(values["decision"])
                if "response" in values:
                    row["sources"] = [s["chunk_id"] for s in values["response"]["sources"]]
    row["elapsed_ms"] = (perf_counter() - start) * 1000
    if any(row["nodes"].count(node) > 1 for node in ("search_again", "regenerate", "recover")):
        raise RuntimeError("Retry limit exceeded")
    return row


def summarize(rows):
    times = [r["elapsed_ms"] for r in rows]
    return dict(
        attempts=Counter(node for r in rows for node in r["nodes"]),
        retry_passed={node: [r["id"] for r in rows if node in r["nodes"] and r["sources"]]
                      for node in ("search_again", "regenerate", "recover")},
        accepted=sum(bool(r["sources"]) for r in rows if r["answerable"]),
        unanswerable_accepted=sum(bool(r["sources"]) for r in rows if not r["answerable"]),
        avg_ms=mean(times), p50_ms=calculate_percentile(times, 50),
        p95_ms=calculate_percentile(times, 95))


def run():
    service, cached, ids = prepare_dev()
    from app.rag.generator import BibleGenerator
    from app.rag.graph import BibleRAGGraph
    results = {}
    for model in MODELS:
        service.generator = BibleGenerator(model_name=model)
        local_api("/api/generate", dict(model=model, prompt="", stream=False))
        info = next(m for m in local_api("/api/ps")["models"] if m["name"] == model)
        graph = BibleRAGGraph(service, retry=True, recover_quotes=True)
        rows = [measure(graph, item) for item, _ in cached]
        if any(r["retrieve"] != ids[r["id"]] for r in rows):
            raise ValueError("Initial ranking mismatch")
        results[model] = dict(rows=rows, summary=summarize(rows), digest=info["digest"])
    now = datetime.now().astimezone()
    target = RESULTS / f"retries_dev_{now:%Y%m%d_%H%M%S_%f}.json"
    with target.open("x", encoding="utf8") as out:
        json.dump(dict(results=results, timestamp=now.isoformat(), dataset_sha256=BASE_HASH,
                       split="dev", repeats=1, temperature=0, python=platform.python_version(),
                       routing=False, retry=True, recover_quotes=True, top_k=5, candidate_k=50,
                       rrf_k=10, ollama=local_api("/api/version")["version"]), out, indent=2)
    return target.name, results


if __name__ == "__main__":
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, results = run()
    except Exception as exc:
        raise SystemExit(f"Retry evaluation failed ({type(exc).__name__})") from None
    print(filename)
    for model, result in results.items():
        print(model, result["summary"])
