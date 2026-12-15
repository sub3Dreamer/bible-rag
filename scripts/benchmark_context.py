"""Shared Top5 retrieval and paired evaluation of generation contexts."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import json
import os
import platform
from statistics import mean
import time

from app.rag.bm25_retriever import BM25Retriever
from app.rag.context_expansion import ContextBuilder
from app.rag.evaluator import collect_verse_ids
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.retrieval_diagnostics import measure
from scripts.benchmark_bm25_tokenizers import REFERENCE, RESULTS, load_benchmark_inputs
from scripts.evaluate_retriever_comparison import BASE_HASH, benchmark, gold_for
from scripts.retrieval_evaluation_common import summarize_results


def evaluate(builder, hits, questions, mode, budget):
    rows = []
    for q in questions:
        qid = q["id"]
        start = time.perf_counter()
        passages, tokens = builder.build(hits[qid], mode, budget)
        elapsed = (time.perf_counter() - start) * 1000
        ids = [p["chunk_id"] for p in passages]
        rows.append(dict(id=qid, ids=ids, tokens=tokens, verses=len(collect_verse_ids(passages)),
                         missed_anchors=len({h["chunk_id"] for h in hits[qid]} - set(ids)),
                         search_time_ms=elapsed, **measure(passages, gold_for(q))))
    summary = summarize_results(rows)
    summary.update(avg_tokens=mean(s["tokens"] for s in rows),
                   avg_verses=mean(s["verses"] for s in rows),
                   dropped_questions=sum(bool(s["missed_anchors"]) for s in rows))
    return dict(summary=summary, rows=rows)


def run():
    dense, chunks, questions, _, prior = load_benchmark_inputs(REFERENCE)
    hybrid = HybridRetriever(dense_retriever=dense, bm25_retriever=BM25Retriever(chunks=chunks))
    retrieval = benchmark({"hybrid": hybrid}, questions, 5, 3)["hybrid"]
    ids = retrieval["first_run_ids"]
    if retrieval["changed_ids"] or ids != prior["independent_search"]["5"]["hybrid"]["first_run_ids"]:
        raise ValueError("Baseline mismatch")
    tokenizer = dense.embeddings.model.tokenizer
    def token_count(text):
        return len(tokenizer.encode(text, add_special_tokens=False, truncation=False))

    builder = ContextBuilder(chunks, token_count)
    hits = {qid: [{"chunk_id": cid} for cid in ranked] for qid, ranked in ids.items()}
    contexts = {
        f"{mode}_{budget}": evaluate(builder, hits, questions, mode, budget)
        for budget in (1024, 2048) for mode in ("top5", "parent", "adjacent")
    }
    now = datetime.now().astimezone()
    report = dict(retrieval=retrieval, contexts=contexts, reference=REFERENCE,
                  dataset_sha256=BASE_HASH, split="dev", candidate_k=50, rrf_k=10,
                  top_k=5, tokenizer=prior["metadata"]["model"], python=platform.python_version(),
                  timestamp=now.isoformat(), retrieval_repeats=3, context_repeats=1,
                  context_timing="assembly_only_ms")
    target = RESULTS / f"context_v3_dev_{now:%Y%m%d_%H%M%S_%f}.json"
    with target.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return target.name, report


if __name__ == "__main__":
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, report = run()
    except Exception as exc:
        raise SystemExit(f"Context evaluation failed ({type(exc).__name__})") from None
    print(filename, report["retrieval"]["summary"])
    original = {s["id"] for s in report["retrieval"]["samples"] if s["full_coverage"]}
    for name, data in report["contexts"].items():
        full = {s["id"] for s in data["rows"] if s["full_coverage"]}
        print(name, data["summary"], sorted(full-original), sorted(original-full))
