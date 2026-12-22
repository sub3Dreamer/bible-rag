"""Pair local Ollama models on identical dev retrieval results."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import hashlib
from http.client import HTTPConnection
import json
import os
import platform
from statistics import mean
from time import perf_counter
from unittest.mock import patch

from app.ingestion.loader import load_jsonl
from app.rag.evaluator import evaluate_question
from app.rag.generator import QWEN3_MODELS
from app.rag.verse_selection import InvalidReference, select_verses
from scripts.answer_quality import quality_summary, queue_review, review
from scripts.benchmark_bm25_tokenizers import RESULTS, REFERENCE
from scripts.evaluate_retriever_comparison import BASE_HASH, DATASET, gold_for
from scripts.retrieval_evaluation_common import calculate_percentile

MODELS = ("qwen2.5:3b", "qwen2.5:7b")


def local_api(path, body=None):
    conn = HTTPConnection("127.0.0.1", 11434, timeout=180)
    try:
        if body is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError("Ollama request failed")
        return json.loads(response.read())
    finally:
        conn.close()


def evidence_errors(generation, chunks, normalize):
    errors = set()
    ids = set(generation["source_ids"])
    evidence = generation["evidence"]
    if ids - {e["source_id"] for e in evidence}:
        errors.add("missing_evidence")
    if any(not 1 <= i <= len(chunks) for i in ids):
        errors.add("unknown_source")
    for entry in evidence:
        i = entry["source_id"]
        if i not in ids:
            errors.add("undeclared_source")
        if not 1 <= i <= len(chunks):
            errors.add("unknown_source")
        elif normalize(entry["quote"]) not in normalize(chunks[i - 1]["text"]):
            errors.add("quote_mismatch")
    return sorted(errors)


def evaluate_selection(rag, item, chunks, pending=None):
    row = dict(id=item["id"], answerable=item["answerable"])
    selected = []
    start = perf_counter()
    try:
        selected = select_verses(rag.generator.llm, item["question"], chunks)
    except json.JSONDecodeError:
        row["status"] = "invalid_json"
    except InvalidReference:
        row["status"] = "invalid_reference"
    except ValueError:
        row["status"] = "invalid_schema"
    else:
        row["status"] = "accepted" if selected else ("no_sources" if chunks else "empty_retrieval")
    row["elapsed_ms"] = (perf_counter() - start) * 1000
    row["source_ids"] = list(dict.fromkeys(v["chunk_id"] for v in selected))
    row["verse_ids"] = [(v["chunk_id"], v["start_verse"]) for v in selected]
    if item["answerable"]:
        cited = [c for c in chunks if c["chunk_id"] in row["source_ids"]]
        row["gold"] = evaluate_question(cited, **gold_for(item))
        row["verse_gold"] = evaluate_question(selected, **gold_for(item))
    if pending is not None:
        quotes = [v["quote"] for v in selected]
        queue_review(pending, row, item, chunks, "\n".join(quotes), quotes)
    return row


def evaluate_one(rag, item, chunks, pending=None):
    row = dict(id=item["id"], answerable=item["answerable"], source_ids=[])
    with patch.object(rag, "validate_evidence", wraps=rag.validate_evidence) as validate:
        start = perf_counter()
        try:
            response = rag.answer_from_chunks(item["question"], chunks)
        except json.JSONDecodeError:
            row["status"] = "invalid_json"
        except ValueError:
            row["status"] = "invalid_schema"
        else:
            row["source_ids"] = [s["chunk_id"] for s in response["sources"]]
            if not chunks:
                row["status"] = "empty_retrieval"
            elif response["sources"]:
                row["status"] = "accepted"
            elif validate.call_args.args[0]["source_ids"]:
                row["status"] = "rejected_evidence"
                row["errors"] = evidence_errors(validate.call_args.args[0], chunks, rag.normalize_text)
            else:
                row["status"] = "no_sources"
        row["elapsed_ms"] = (perf_counter() - start) * 1000
        if pending is not None:
            accepted = row["status"] == "accepted"
            quotes = [e["quote"] for e in validate.call_args.args[0]["evidence"]] if accepted else []
            queue_review(pending, row, item, chunks, response["answer"] if accepted else "", quotes)
    if item["answerable"]:
        cited = [c for c in chunks if c["chunk_id"] in row["source_ids"]]
        row["gold"] = evaluate_question(cited, **gold_for(item))
    return row


def summarize(rows):
    times = [r["elapsed_ms"] for r in rows]
    answerable = [r for r in rows if r["answerable"]]
    return dict(
        answerable=Counter(r["status"] for r in answerable),
        unanswerable=Counter(r["status"] for r in rows if not r["answerable"]),
        gold_hits=sum(r["gold"]["hit"] for r in answerable),
        gold_full=sum(r["gold"]["full_coverage"] for r in answerable),
        errors=Counter(e for r in rows for e in r.get("errors", [])),
        verse_metrics={key: mean(r["verse_gold"][key] for r in answerable)
                       for key in answerable[0]["verse_gold"]} if answerable and "verse_gold" in answerable[0] else {},
        avg_ms=mean(times), p50_ms=calculate_percentile(times, 50),
        p95_ms=calculate_percentile(times, 95),
    )


def prepare_dev():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", ANONYMIZED_TELEMETRY="False",
                      LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false",
                      LANGCHAIN_TRACING="false", NO_PROXY="127.0.0.1,localhost",
                      no_proxy="127.0.0.1,localhost")
    from app.rag.service import BibleRAG

    if hashlib.sha256(DATASET.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("Dataset changed")
    dev = [q for q in load_jsonl(str(DATASET)) if q["split"] == "dev"]
    reference = json.loads((RESULTS / REFERENCE).read_text(encoding="utf8"))
    expected = reference["independent_search"]["5"]["hybrid"]["first_run_ids"]
    if len(dev) != 30 or {q["id"] for q in dev if q["answerable"]} != set(expected):
        raise ValueError("Unexpected cohort")
    rag = BibleRAG()
    cached = [(q, rag.retriever.search(q["question"], translation_id=q["translation_id"], k=5))
              for q in dev]
    ids = {q["id"]: [p["chunk_id"] for p in chunks] for q, chunks in cached}
    if any(ids[i] != ranked for i, ranked in expected.items()):
        raise ValueError("Top5 mismatch")
    return rag, cached, ids


def run(compare_selection=False, quality=False, *, review_session=None, models=None, event_probe=False):
    if review_session is not None and not quality:
        raise ValueError("Review requires quality grading")
    rag, cached, ids = prepare_dev()
    from app.rag.generator import BibleGenerator

    results = {}
    if event_probe:
        from scripts.compare_web import ComparisonQuery, build_mapping, generate_experiment
        mappings = build_mapping(rag.retriever)
        probe = ComparisonQuery(question="선한 사마리아인 비유를 알려주세요", strategy="route", event_context=True)
    pending = [] if quality else None
    for name in models or MODELS:
        rag.generator = BibleGenerator(model_name=name)
        start = perf_counter()
        local_api("/api/generate", {"model": name, "stream": False, "prompt": "",
                                    "options": {"num_ctx": 4096}})
        load_ms = (perf_counter() - start) * 1000
        rows = [evaluate_one(rag, q, chunks, pending) for q, chunks in cached]
        info = next(m for m in local_api("/api/ps")["models"] if m["name"] == name)
        results[name] = dict(rows=rows, summary=summarize(rows), digest=info["digest"],
                             quantization=info["details"]["quantization_level"],
                             bytes_loaded=info["size"], vram_bytes=info["size_vram"],
                             context_length=info.get("context_length"), preload_ms=load_ms,
                             reasoning=False if name in QWEN3_MODELS else None)
        if event_probe:
            answer = generate_experiment(rag, mappings, probe)
            results[name]["probe"] = dict(context=answer.context_status, status=answer.verified.status,
                                          reason=answer.reason, citations=len(answer.verified.sources))
        if compare_selection:
            selected = [evaluate_selection(rag, q, chunks, pending) for q, chunks in cached]
            results[name + "/extractive"] = dict(rows=selected, summary=summarize(selected),
                                                  model=name)
    if quality:
        if review_session is not None:
            review_session.capture(cached, pending)
        review(local_api, pending)
        for data in results.values():
            data["summary"]["quality"] = quality_summary(data["rows"])
    now = datetime.now().astimezone()
    target = RESULTS / f"generators_dev_{now:%Y%m%d_%H%M%S_%f}.json"
    with target.open("x", encoding="utf8") as f:
        json.dump(dict(results=results, retrieval_ids=ids, reference=REFERENCE,
                       dataset_sha256=BASE_HASH, timestamp=now.isoformat(), repeats=1,
                       python=platform.python_version(), ollama=local_api("/api/version")["version"],
                       temperature=0, top_k=5, candidate_k=50, rrf_k=10), f, indent=2)
    return target.name, results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--event-probe", action="store_true")
    parser.add_argument("--model", action="append", choices=MODELS + QWEN3_MODELS)
    parser.add_argument("--compare-selection", action="store_true")
    parser.add_argument("--quality", action="store_true", help="Grade accepted answers locally with 7B")
    args = parser.parse_args()
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, results = run(args.compare_selection, args.quality, models=args.model,
                                    event_probe=args.event_probe)
    except Exception as exc:
        raise SystemExit(f"Generator benchmark failed ({type(exc).__name__})") from None
    print(filename)
    for model, data in results.items():
        print(model, data["summary"])
        if "vram_bytes" in data:
            print(data["vram_bytes"], data["bytes_loaded"], data["context_length"])
            print(data.get("probe", {}))
