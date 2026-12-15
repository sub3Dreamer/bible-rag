"""Paired end-to-end dev comparison. Persist no question, passage or answer text."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from importlib.metadata import version
import json
import os
import platform
from statistics import mean
from time import perf_counter
from unittest.mock import patch

from app.rag.evaluator import evaluate_question
from scripts.answer_quality import quality_summary, queue_review, review
from scripts.benchmark_generators import BASE_HASH, MODELS, RESULTS, gold_for, local_api, prepare_dev
from scripts.retrieval_evaluation_common import calculate_percentile

OPTIONS = dict(routing=True, check_evidence=True, recover_quotes=True, retry=True)


def measure(engine, service, item, pending):
    from app.rag.generator import InvalidGeneration
    from langsmith import tracing_context

    quotes = []
    verify = service.verified_response

    def capture(question, chunks, generation):
        result = verify(question, chunks, generation)
        if result["sources"]:
            quotes[:] = [e["quote"] for e in generation["evidence"]]
        return result

    with tracing_context(enabled=False, parent=False), patch.object(service, "verified_response", capture):
        start = perf_counter()
        try:
            result = engine.ask(item["question"], translation_id=item["translation_id"], k=5)
        except (InvalidGeneration, json.JSONDecodeError):
            return dict(id=item["id"], answerable=item["answerable"], status="invalid_generation",
                        elapsed_ms=(perf_counter() - start) * 1000, source_ids=[], context_gold="unknown",
                        gold=evaluate_question([], **gold_for(item)) if item["answerable"] else None)
        elapsed = (perf_counter() - start) * 1000
    chunks = result["retrieved_chunks"]
    ids = [c["chunk_id"] for c in result["sources"]]
    by_id = {c["chunk_id"]: c for c in chunks}
    if bool(ids) != bool(quotes) or not set(ids) <= by_id.keys():
        raise ValueError("Citation capture mismatch")
    row = dict(id=item["id"], answerable=item["answerable"], elapsed_ms=elapsed,
               status="accepted" if ids else "abstained", source_ids=ids,
               retrieval_ids=[c["chunk_id"] for c in chunks])
    if item["answerable"]:
        row["retrieval"] = evaluate_question(chunks, **gold_for(item))
        row["gold"] = evaluate_question([by_id[i] for i in ids], **gold_for(item))
    queue_review(pending, row, item, chunks, result["answer"], quotes)
    return row


def summarize(rows):
    times = [r["elapsed_ms"] for r in rows]
    answerable = [r for r in rows if r["answerable"]]
    retrieval = [r["retrieval"] for r in answerable if "retrieval" in r]
    return dict(
        quality=quality_summary(rows), retrieval_count=len(retrieval),
        retrieval={k: mean(m[k] for m in retrieval) for k in retrieval[0]} if retrieval else {},
        cited_hits=sum(r["gold"]["hit"] for r in answerable),
        cited_full=sum(r["gold"]["full_coverage"] for r in answerable),
        accepted=sum(bool(r["source_ids"]) for r in answerable),
        unanswerable_accepted=sum(bool(r["source_ids"]) for r in rows if not r["answerable"]),
        errors=sum(r["status"] == "invalid_generation" for r in rows),
        avg_ms=mean(times), p50_ms=calculate_percentile(times, 50),
        p95_ms=calculate_percentile(times, 95))


def paired(rows):
    baseline, graph = rows["baseline"], rows["graph"]
    if ([r["id"] for r in baseline] != [r["id"] for r in graph]
            or len({r["id"] for r in baseline}) != len(baseline)):
        raise ValueError("Unpaired results")
    return dict(
        gained=[b["id"] for a, b in zip(baseline, graph) if not a["source_ids"] and b["source_ids"]],
        lost=[a["id"] for a, b in zip(baseline, graph) if a["source_ids"] and not b["source_ids"]],
        avg_delta_ms=mean(b["elapsed_ms"] - a["elapsed_ms"] for a, b in zip(baseline, graph)),
    )


def run():
    service, cached, expected = prepare_dev()
    from app.rag.generator import BibleGenerator
    from app.rag.graph import BibleRAGGraph

    results, pending = {}, []
    for model in MODELS:
        service.generator = BibleGenerator(model_name=model)
        local_api("/api/generate", dict(model=model, prompt="", stream=False))
        info = next(m for m in local_api("/api/ps")["models"] if m["name"] == model)
        engines = dict(baseline=service, graph=BibleRAGGraph(service, **OPTIONS))
        rows = {key: [] for key in engines}
        for i, (item, _) in enumerate(cached):
            for key in (reversed(engines) if i % 2 else engines):
                row = measure(engines[key], service, item, pending)
                if key == "baseline" and "retrieval_ids" in row and row["retrieval_ids"] != expected[row["id"]]:
                    raise ValueError("Baseline ranking mismatch")
                rows[key].append(row)
        results[model] = dict(rows=rows, paired=paired(rows), digest=info["digest"],
                              quantization=info["details"]["quantization_level"],
                              context_length=info.get("context_length"))
    review(local_api, pending)
    for data in results.values():
        data["summary"] = {k: summarize(rows) for k, rows in data["rows"].items()}
    now = datetime.now().astimezone()
    target = RESULTS / f"integrated_dev_{now:%Y%m%d_%H%M%S_%f}.json"
    with target.open("x", encoding="utf8") as out:
        json.dump(dict(results=results, timestamp=now.isoformat(), dataset_sha256=BASE_HASH,
                       split="dev", repeats=1, temperature=0, python=platform.python_version(),
                       platform=platform.system(), langgraph=version("langgraph"), graph=OPTIONS,
                       top_k=5, candidate_k=50, rrf_k=10, order="alternating_baseline_first",
                       ollama=local_api("/api/version")["version"]), out, indent=2, allow_nan=False)
    return target.name, results


if __name__ == "__main__":
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, results = run()
    except Exception as exc:
        raise SystemExit(f"Integrated evaluation failed ({type(exc).__name__})") from None
    print(filename)
    for model, data in results.items():
        print(model, data["paired"])
        for key, summary in data["summary"].items():
            print(key, summary)
