"""Compare original, expanded and fused queries on the fixed dev cohort."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import json
import os
import platform

from app.rag.bm25_retriever import BM25Retriever
from app.rag.expanded_retriever import ExpandedRetriever, expand
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.retrieval_diagnostics import measure
from scripts.benchmark_bm25_tokenizers import REFERENCE, RESULTS, load_benchmark_inputs
from scripts.evaluate_retriever_comparison import BASE_HASH, benchmark, gold_for, search


def run():
    dense, chunks, questions, _, prior = load_benchmark_inputs(REFERENCE)
    hybrid = HybridRetriever(dense_retriever=dense, bm25_retriever=BM25Retriever(chunks=chunks))
    engines = {
        "original": hybrid,
        "expanded": ExpandedRetriever(hybrid, combine=False),
        "combined": ExpandedRetriever(hybrid, combine=True),
    }
    results = benchmark(engines, questions, 5, 3)
    baseline = results["original"]["first_run_ids"]
    if baseline != prior["independent_search"]["5"]["hybrid"]["first_run_ids"]:
        raise ValueError("Baseline mismatch")
    if any(r["changed_ids"] for r in results.values()):
        raise ValueError("Unstable ranking")
    diagnostic = {}
    for item in questions:
        qid = item["id"]
        if expand(item["question"]) == item["question"]:
            continue
        diagnostic[qid] = {}
        for name, engine in engines.items():
            rows, _ = search(engine, item, 50)
            if [p["chunk_id"] for p in rows[:5]] != results[name]["first_run_ids"][qid]:
                raise ValueError("Prefix mismatch")
            diagnostic[qid][name] = measure(rows, gold_for(item))
    now = datetime.now().astimezone()
    report = dict(results=results, ranks_at_50=diagnostic, dataset_sha256=BASE_HASH,
                  reference=REFERENCE, split="dev", repeats=3, top_k=5, candidate_k=50,
                  rrf_k=10, warmup=1, timestamp=now.isoformat(), python=platform.python_version(),
                  model=prior["metadata"]["model"], device="cpu", tokenizer="regex")
    target = RESULTS / f"expansion_v3_dev_{now:%Y%m%d_%H%M%S_%f}.json"
    with target.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return target.name, report


if __name__ == "__main__":
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, report = run()
    except Exception as exc:
        raise SystemExit(f"Expansion benchmark failed ({type(exc).__name__})") from None
    print(filename)
    for qid, measurements in report["ranks_at_50"].items():
        print(qid, [m["first_rank"] for m in measurements.values()])
    for name, result in report["results"].items():
        print(name, result["summary"])
        for key in ("hit", "full_coverage"):
            before, after = ({s["id"] for s in engine["samples"] if s[key]}
                             for engine in (report["results"]["original"], result))
            print(key, sorted(after-before), sorted(before-after))
