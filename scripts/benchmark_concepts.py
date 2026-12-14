"""Paired dev comparison for concept tags and question decomposition."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import json
import os
import platform

from app.rag.bm25_retriever import BM25Retriever
from app.rag.concept_retriever import ConceptRetriever, clauses, tags
from app.rag.hybrid_retriever import HybridRetriever
from scripts.benchmark_bm25_tokenizers import REFERENCE, RESULTS, load_benchmark_inputs
from scripts.evaluate_retriever_comparison import BASE_HASH, benchmark


def run():
    dense, chunks, questions, _, prior = load_benchmark_inputs(REFERENCE)
    hybrid = HybridRetriever(dense_retriever=dense, bm25_retriever=BM25Retriever(chunks=chunks))
    engines = {
        "baseline": hybrid,
        "tags": ConceptRetriever(hybrid, use_tags=True, decompose=False),
        "split": ConceptRetriever(hybrid, use_tags=False, decompose=True),
        "combined": ConceptRetriever(hybrid, use_tags=True, decompose=True),
    }
    results = benchmark(engines, questions, 5, 3)
    base = results["baseline"]["first_run_ids"]
    if base != prior["independent_search"]["5"]["hybrid"]["first_run_ids"]:
        raise ValueError("Baseline mismatch")
    for result in results.values():
        if result["changed_ids"]:
            raise ValueError("Unstable ranking")
        result["different_top5"] = [qid for qid, ids in base.items()
                                    if ids != result["first_run_ids"][qid]]
    counts = {q["id"]: [len(tags(q["question"])), len(clauses(q["question"]))]
              for q in questions}
    now = datetime.now().astimezone()
    report = dict(results=results, tag_and_clause_counts=counts, dataset_sha256=BASE_HASH,
                  reference=REFERENCE, split="dev", repeats=3, top_k=5, candidate_k=50,
                  rrf_k=10, warmup=1, timestamp=now.isoformat(), python=platform.python_version(),
                  model=prior["metadata"]["model"], device="cpu", tokenizer="regex")
    target = RESULTS / f"concepts_v3_dev_{now:%Y%m%d_%H%M%S_%f}.json"
    with target.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return target.name, report


if __name__ == "__main__":
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, report = run()
    except Exception as exc:
        raise SystemExit(f"Concept benchmark failed ({type(exc).__name__})") from None
    print(filename)
    print({i: n for i, n in report["tag_and_clause_counts"].items() if any(n)})
    for name, result in report["results"].items():
        print(name, result["summary"], result["different_top5"])
        for metric in ("hit", "full_coverage"):
            before, after = ({s["id"] for s in r["samples"] if s[metric]}
                             for r in (report["results"]["baseline"], result))
            print(metric, sorted(after-before), sorted(before-after))
