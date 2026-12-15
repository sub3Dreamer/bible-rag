import argparse
from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
import json
import os
import platform
from unittest.mock import patch

from app.rag.bm25_retriever import BM25Retriever
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.query_router import QueryRouter
from scripts.benchmark_bm25_tokenizers import REFERENCE, RESULTS, load_benchmark_inputs
from scripts.evaluate_retriever_comparison import BASE_HASH, benchmark


class GraphSearch:
    """Run the real graph and retrieval with a deterministic abstaining generator."""
    def __init__(self, hybrid):
        from app.rag.graph import BibleRAGGraph
        from app.rag.service import BibleRAG
        with patch("app.rag.service.HybridRetriever", return_value=hybrid), \
                patch("app.rag.service.BibleGenerator") as generator:
            generator.return_value.generate.return_value = dict(answer="mock", source_ids=[], evidence=[])
            self.graph = BibleRAGGraph(BibleRAG(), routing=True)

    def search(self, **kwargs):
        return self.graph.ask(**kwargs)["retrieved_chunks"]


def run(detect_literal=True, compare_graph=False):
    if compare_graph and detect_literal:
        raise ValueError("Graph routing uses explicit quotes only")
    dense, chunks, questions, _, prior = load_benchmark_inputs(REFERENCE)
    lexical = BM25Retriever(chunks=chunks)
    hybrid = HybridRetriever(dense_retriever=dense, bm25_retriever=lexical)
    router = QueryRouter(hybrid, lexical, chunks, detect_literal=detect_literal)
    engines = {"baseline": hybrid, "routed": router}
    if compare_graph:
        engines["graph_mock_generation"] = GraphSearch(hybrid)
    results = benchmark(engines, questions, 5, 3)
    if compare_graph and results["graph_mock_generation"]["first_run_ids"] != results["routed"]["first_run_ids"]:
        raise ValueError("Graph route ranking mismatch")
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
    if compare_graph:
        from importlib.metadata import version
        report.update(python=platform.python_version(), langgraph=version("langgraph"),
                      model="intfloat/multilingual-e5-small", generation="mock")
    prefix = "graph_routing" if compare_graph else "routing"
    target = RESULTS / f"{prefix}_v3_dev_{now:%Y%m%d_%H%M%S_%f}.json"
    with target.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return target.name, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quotes-only", action="store_true")
    parser.add_argument("--compare-graph", action="store_true")
    args = parser.parse_args()
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, report = run(not (args.quotes_only or args.compare_graph), args.compare_graph)
    except Exception as exc:
        raise SystemExit(f"Routing failed ({type(exc).__name__})") from None
    print(filename, report["route_counts"])
    for key, result in report["results"].items():
        print(key, result["summary"])
        print([(s["id"], s["category"], report["routes"][s["id"]], s["reciprocal_rank"], s["full_coverage"])
               for s in result["samples"][:28] if report["routes"][s["id"]] != "hybrid"])
