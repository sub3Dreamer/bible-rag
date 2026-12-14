"""KRV chunk size experiment. Evaluate Top5 and a separate 25-unique-verse budget."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import os
from statistics import mean

from app.ingestion.chunker import chunk_verses
from app.ingestion.loader import load_jsonl
from app.ingestion.validator import validate_verses
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.retrieval_diagnostics import measure
from scripts.evaluate_retriever_comparison import ROOT, gold_for

CONFIGS = {"5": (5, 0), "3": (3, 0), "7": (7, 0), "10": (10, 0), "5o2": (5, 2)}


def experiment_chunks(size, overlap):
    records = load_jsonl(str(ROOT / "data/processed/krv.jsonl"))
    if len(records) != 31101 or validate_verses(records):
        raise ValueError("Invalid KRV records")
    chunks = chunk_verses(records, size, overlap=overlap)
    if any(c["translation_id"] != "krv" or c["end_verse"] - c["start_verse"] >= size
           for c in chunks):
        raise ValueError("Invalid chunk ranges")
    return chunks


def distinct_verses(passages):
    seen = set()
    for p in passages:
        for v in range(p["start_verse"], p["end_verse"] + 1):
            key = p["book_id"], p["chapter"], v
            if key not in seen:
                seen.add(key)
                yield dict(book_id=key[0], chapter=key[1], start_verse=v, end_verse=v)


def at_budget(passages, gold, limit=25):
    top = passages[:5]
    unique = len(list(distinct_verses(top)))
    total = sum(p["end_verse"] - p["start_verse"] + 1 for p in top)
    verses = list(distinct_verses(passages))[:limit]
    if len(verses) < limit:
        raise ValueError("Insufficient verses")
    metrics = measure(verses, gold)
    return dict(top5_unique=unique, top5_duplicates=total-unique,
                hit=metrics["hit"], range_recall=metrics["recall"],
                verse_recall=metrics["verse_recall"], full_coverage=metrics["full_coverage"],
                verse_rr=metrics["reciprocal_rank"])


def budget_report(dense, bm25, questions, report):
    engine = HybridRetriever(dense_retriever=dense, bm25_retriever=bm25)
    top = report["independent_search"][5]["hybrid"]
    if top["changed_ids"] or report["prefix_evaluation"]["top5_mismatch_ids"]["hybrid"]:
        raise ValueError("Unstable retrieval")
    rows = {}
    for item in questions:
        # k=50 preserves the same candidate depth as the production Top5 search.
        ranked = engine.search(item["question"], translation_id=item["translation_id"], k=50)
        if [p["chunk_id"] for p in ranked[:5]] != top["first_run_ids"][item["id"]]:
            raise ValueError("Top5 mismatch")
        rows[item["id"]] = at_budget(ranked, gold_for(item))
    return {"unique_verse_limit": 25, "questions": rows,
            "summary": {k: mean(row[k] for row in rows.values()) for k in next(iter(rows.values()))}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("strategy", choices=CONFIGS)
    args = parser.parse_args()
    from scripts.benchmark_e5 import run
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, report = run("small", chunk_config=CONFIGS[args.strategy])
    except Exception as exc:
        raise SystemExit(f"Chunk benchmark failed ({type(exc).__name__})") from None
    print(filename, report["metadata"]["count"], report["budget"]["summary"])


if __name__ == "__main__":
    main()
