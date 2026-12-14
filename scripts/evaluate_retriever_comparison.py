"""Local dev-only retrieval benchmark. Never serialize passages or questions."""
import argparse
from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
from statistics import mean
import time

from app.rag.hybrid_retriever import (
    HybridRetriever, DEFAULT_CANDIDATE_K, DEFAULT_RRF_K, DEFAULT_TOP_K,
)
from app.rag.retrieval_diagnostics import diagnose, measure
from scripts.retrieval_evaluation_common import (
    load_evaluation_questions, summarize_categories, summarize_results,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/evaluation/questions_v3.jsonl"
DEPTHS = (5, 10, 20, 50, 100)
BASE_HASH = "5d4deb4f828e3877de13027eb0688eaea87204f6687ce891351be0460a953ec8"
BASE = dict(hit=22/28, mrr=.610714, range_recall=.767857,
            verse_recall=.641632, full_coverage=13/28, avg_search_ms=35.90)


def search(engine, item, k):
    start = time.perf_counter()
    passages = engine.search(question=item["question"], translation_id=item["translation_id"], k=k)
    return passages, (time.perf_counter() - start) * 1000


def gold_for(item):
    return {key: item[key] for key in ("relevant_groups", "relevant_verses") if key in item}


def benchmark(engines, questions, k, repeats):
    report = {}
    for name, engine in engines.items():
        search(engine, questions[0], k)
        rows, ordered, changed = [], {}, set()
        runs = []
        for _ in range(repeats):
            batch = []
            for item in questions:
                passages, ms = search(engine, item, k)
                ids = [p["chunk_id"] for p in passages]
                qid = item["id"]
                if ordered.setdefault(qid, ids) != ids:
                    changed.add(qid)
                batch.append(dict(id=qid, category=item["category"], search_time_ms=ms,
                                  **measure(passages, gold_for(item))))
            runs.append(summarize_results(batch))
            rows.extend(batch)
        report[name] = {
            "summary": summarize_results(rows), "by_category": summarize_categories(rows),
            "runs": runs, "samples": rows, "first_run_ids": ordered,
            "changed_ids": sorted(changed),
        }
    return report


def aggregate_depth(rows):
    # Prefix 평가에는 지연 시간을 부여하지 않는다.
    summary = {"status": dict(Counter(row["status"] for row in rows)),
               "full_coverage_lost": sum(row["full_coverage_lost"] for row in rows)}
    for name in ("dense", "bm25", "hybrid", "hybrid_top5", "fused_union"):
        summary[name] = {
            metric: mean(row[name][metric] for row in rows)
            for metric in ("hit", "reciprocal_rank", "recall", "verse_recall",
                           "full_coverage", "returned")
        }
    return summary


def compare(dense, bm25, questions, repeats=3, independent_depths=False):
    hybrid = HybridRetriever(dense_retriever=dense, bm25_retriever=bm25)
    engines = {"dense": dense, "bm25": bm25, "hybrid": hybrid}
    independent = {}
    for k in DEPTHS if independent_depths else (DEFAULT_TOP_K,):
        independent[k] = benchmark(engines, questions, k, repeats)
        independent[k]["hybrid"]["candidate_k"] = max(k, DEFAULT_CANDIDATE_K)

    top = independent[DEFAULT_TOP_K]
    rows = {}
    mismatches = {name: [] for name in engines}
    for item in questions:
        qid = item["id"]
        d, b = [search(engine, item, max(DEPTHS))[0] for engine in (dense, bm25)]
        rows[qid] = {k: diagnose(d, b, gold_for(item), k) for k in DEPTHS}
        prefixes = {
            "dense": [p["chunk_id"] for p in d[:DEFAULT_TOP_K]],
            "bm25": [p["chunk_id"] for p in b[:DEFAULT_TOP_K]],
            "hybrid": rows[qid][DEFAULT_CANDIDATE_K]["top5_ids"],
        }
        for name, ids in prefixes.items():
            if ids != top[name]["first_run_ids"][qid]:
                mismatches[name].append(qid)

    return {
        "independent_search": independent,
        "prefix_evaluation": {
            "questions": rows,
            "summary": {k: aggregate_depth([row[k] for row in rows.values()]) for k in DEPTHS},
            "top5_mismatch_ids": mismatches,
        },
    }


def run(args):
    digest = hashlib.sha256(DATASET.read_bytes()).hexdigest()
    questions, excluded = load_evaluation_questions(args.split, DATASET)
    if (len(questions) != 28 or len({q["id"] for q in questions}) != 28
            or any(not re.fullmatch(r"q[0-9]+", q["id"]) or q["translation_id"] != "krv"
                   or "relevant_groups" not in q for q in questions)):
        raise ValueError("dev v3")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", ANONYMIZED_TELEMETRY="False")
    from app.rag.exact_retriever import ExactDenseRetriever
    from app.rag.bm25_retriever import BM25Retriever

    dense = ExactDenseRetriever()
    report = compare(dense, BM25Retriever(), questions, args.repeats, args.independent_depths)
    now = datetime.now().astimezone()
    report["metadata"] = dict(
        dataset=DATASET.name, dataset_sha256=digest, split=args.split, questions=len(questions),
        excluded=excluded, repeats=args.repeats, warmup_per_engine=1, depths=DEPTHS,
        top_k=DEFAULT_TOP_K, candidate_k=DEFAULT_CANDIDATE_K, rrf_k=DEFAULT_RRF_K,
        dense_backend="exact", model="intfloat/multilingual-e5-small", device="cpu",
        space=dense.space, collection=dense.collection.name, timestamp=now.isoformat(),
        python=platform.python_version(), system=platform.system(), machine=platform.machine(),
        packages={p: version(p) for p in ("chromadb", "numpy", "rank-bm25", "sentence-transformers")},
    )
    metrics = report["independent_search"][DEFAULT_TOP_K]["hybrid"]["summary"]
    if digest == BASE_HASH:
        report["baseline_delta"] = {key: metrics[key] - value for key, value in BASE.items()}
    path = DATASET.parent / "results" / f"retriever_comparison_v3_dev_{now:%Y%m%d_%H%M%S_%f}.json"
    path.parent.mkdir(exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
    return path.name, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--split", choices=["dev"], default="dev")
    parser.add_argument("--depths", nargs="+", type=int, default=DEPTHS)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--independent-depths", action="store_true")
    args = parser.parse_args()
    if args.dataset.resolve() != DATASET or tuple(args.depths) != DEPTHS or args.repeats < 1:
        parser.error("Expected questions_v3.jsonl, depths 5 10 20 50 100 and positive repeats")
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, report = run(args)
    except Exception as exc:
        raise SystemExit(f"Local evaluation failed ({type(exc).__name__})") from None
    print(filename, report["metadata"]["dataset_sha256"])
    for k, engines in report["independent_search"].items():
        for name, result in engines.items():
            print(k, name, result["summary"], "changed", result["changed_ids"])
    prefix = report["prefix_evaluation"]
    print("prefix mismatches", prefix["top5_mismatch_ids"])
    for k, summary in prefix["summary"].items():
        print(k, json.dumps(summary))
    for qid, row in prefix["questions"].items():
        base = row[DEFAULT_CANDIDATE_K]
        if not base["hybrid_top5"]["full_coverage"]:
            print(qid, base["status"], *(base[n]["first_rank"] for n in ("dense", "bm25", "fused_union")))


if __name__ == "__main__":
    main()
