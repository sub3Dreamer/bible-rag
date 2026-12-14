import argparse
from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
import json
import os

from app.rag.bm25_retriever import BM25Retriever
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.query_router import QueryRouter
from scripts.benchmark_bm25_tokenizers import REFERENCE, RESULTS, load_benchmark_inputs
from scripts.evaluate_retriever_comparison import BASE_HASH, benchmark


def run(detect_literal=True):
    dense, chunks, questions, _, prior = load_benchmark_inputs(REFERENCE)
    lexical = BM25Retriever(chunks=chunks)
    hybrid = HybridRetriever(dense_retriever=dense, bm25_retriever=lexical)
    router = QueryRouter(hybrid, lexical, chunks, detect_literal=detect_literal)
    results = benchmark({"baseline": hybrid, "routed": router}, questions, 5, 3)
    if results["baseline"]["first_run_ids"] != prior["independent_search"]["5"]["hybrid"]["first_run_ids"]:
        raise ValueError("Baseline mismatch")
    if any(r["changed_ids"] for r in results.values()):
        raise ValueError("Unstable ranking")
    routes = {}
    for item in questions:
        name, rows = router.routed_search(item["question"], item["translation_id"])
        if [p["chunk_id"] for p in rows] != results["routed"]["first_run_ids"][item["id"]]:
            raise ValueError("Route mismatch")
        routes[item["id"]] = name
    now = datetime.now().astimezone()
    report = dict(results=results, routes=routes, route_counts=Counter(routes.values()), literal_length=8 if detect_literal else None,
                  dataset_sha256=BASE_HASH, reference=REFERENCE, split="dev", repeats=3,
                  top_k=5, candidate_k=50, rrf_k=10, warmup=1, timestamp=now.isoformat())
    target = RESULTS / f"routing_v3_dev_{now:%Y%m%d_%H%M%S_%f}.json"
    with target.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return target.name, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quotes-only", action="store_true")
    args = parser.parse_args()
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, report = run(not args.quotes_only)
    except Exception as exc:
        raise SystemExit(f"Routing failed ({type(exc).__name__})") from None
    print(filename, report["route_counts"])
    for key, result in report["results"].items():
        print(key, result["summary"])
        print([(s["id"], s["category"], report["routes"][s["id"]], s["reciprocal_rank"], s["full_coverage"])
               for s in result["samples"][:28] if report["routes"][s["id"]] != "hybrid"])
