"""Offline candidate-depth and RRF grid with independent verification."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from importlib.metadata import version
from itertools import product
import json
import os
import platform
from statistics import mean

from app.rag.bm25_retriever import BM25Retriever
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.retrieval_diagnostics import measure
from scripts.benchmark_bm25_tokenizers import REFERENCE, RESULTS, TOKENIZERS, load_benchmark_inputs
from scripts.evaluate_retriever_comparison import BASE_HASH, benchmark, gold_for, search

DEPTHS = (10, 20, 50, 100)
RRF_VALUES = (1, 5, 10, 20, 40, 60, 100)
BASE = (50, 10)
TOP_K = 5
METRICS = ("hit", "reciprocal_rank", "recall", "verse_recall", "full_coverage")


def rank_key(row):
    return tuple(-row["quality"][metric] for metric in METRICS) + (
        row["candidate_k"], row["rrf_k"],
    )


def grid(dense, lexical, questions, depths=DEPTHS, rrf_values=RRF_VALUES):
    cached = [
        (item["id"], gold_for(item), search(dense, item, max(depths))[0],
         search(lexical, item, max(depths))[0])
        for item in questions
    ]
    rows = []
    for depth in depths:
        candidates = [(qid, gold, d[:depth], b[:depth]) for qid, gold, d, b in cached]
        coverage = {}
        for qid, gold, d, b in candidates:
            union = {p["chunk_id"]: p for p in d + b}
            coverage[qid] = measure(list(union.values()), gold)
        candidate_hit = sum(metric["hit"] for metric in coverage.values())
        candidate_full = sum(metric["full_coverage"] for metric in coverage.values())
        for rrf_k in rrf_values:
            samples, ids = {}, {}
            for qid, gold, d, b in candidates:
                passages = reciprocal_rank_fusion([d, b], k=TOP_K, rrf_k=rrf_k)
                samples[qid] = measure(passages, gold)
                ids[qid] = [p["chunk_id"] for p in passages]
            rows.append(dict(
                candidate_k=depth, rrf_k=rrf_k,
                quality={key: mean(s[key] for s in samples.values()) for key in METRICS},
                candidate_hit=candidate_hit, candidate_full=candidate_full,
                candidate_miss_ids=[q for q, s in coverage.items() if not s["hit"]],
                ranked_miss_ids=[q for q, s in samples.items() if not s["hit"] and coverage[q]["hit"]],
                samples=samples, ids=ids,
            ))
    return sorted(rows, key=rank_key)


def run():
    dense, chunks, questions, _, prior = load_benchmark_inputs(REFERENCE)
    experiments = {}
    for name in ("regex", "bigram"):
        bm25 = BM25Retriever(chunks=chunks, tokenizer=TOKENIZERS[name])
        rows = grid(dense, bm25, questions)
        baseline = next(r for r in rows if (r["candidate_k"], r["rrf_k"]) == BASE)
        if name == "regex" and baseline["ids"] != prior["independent_search"]["5"]["hybrid"]["first_run_ids"]:
            raise ValueError("Baseline search mismatch")
        selected = [baseline] if rows[0] is baseline else [baseline, rows[0]]
        independent = []
        for row in selected:
            engine = HybridRetriever(dense_retriever=dense, bm25_retriever=bm25,
                                     candidate_k=row["candidate_k"], rrf_k=row["rrf_k"])
            check = benchmark({"hybrid": engine}, questions, TOP_K, 3)["hybrid"]
            if check["changed_ids"] or check["first_run_ids"] != row["ids"]:
                raise ValueError("Independent search mismatch")
            independent.append(dict(candidate_k=row["candidate_k"], rrf_k=row["rrf_k"], **check))
        experiments[name] = dict(grid=rows, independent=independent)
        del bm25

    now = datetime.now().astimezone()
    report = {
        "metadata": dict(reference=REFERENCE, dataset_sha256=BASE_HASH, split="dev",
                         corpus_sha256=prior["metadata"]["corpus_sha256"], questions=len(questions),
                         timestamp=now.isoformat(), model=prior["metadata"]["model"], device="cpu",
                         candidate_depths=DEPTHS, rrf_values=RRF_VALUES, top_k=TOP_K, repeats=3,
                         warmup=1, python=platform.python_version(), system=platform.system(),
                         packages={p: version(p) for p in ("torch", "numpy", "rank-bm25", "sentence-transformers")}),
        "experiments": experiments,
    }
    target = RESULTS / f"rrf_grid_v3_dev_{now:%Y%m%d_%H%M%S_%f}.json"
    with target.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return target.name, experiments


def main():
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, experiments = run()
    except Exception as exc:
        raise SystemExit(f"RRF benchmark failed ({type(exc).__name__})") from None
    print(filename)
    for name, result in experiments.items():
        for row in result["independent"]:
            print(name, row["candidate_k"], row["rrf_k"], row["summary"])


if __name__ == "__main__":
    main()
