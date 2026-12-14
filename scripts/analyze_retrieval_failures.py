"""Re-evaluate sanitized dev reports without running retrieval."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from app.rag.evaluator import normalize_relevant_groups
from scripts.evaluate_retriever_comparison import BASE_HASH, DATASET
from scripts.retrieval_evaluation_common import load_evaluation_questions, summarize_results

ENGINES = ("dense", "bm25", "hybrid")
CATEGORIES = {"direct_quote", "reference_lookup", "semantic", "narrative",
              "parable", "theological", "multi_passage"}
RESULTS = DATASET.parent / "results"


def min_chunks(groups):
    """Estimate from aligned 5-verse blocks, assuming consecutive numbering per chapter."""
    return min(len({
        (r["book_id"], r["chapter"], (v - 1) // 5)
        for r in group for v in range(r["start_verse"], r["end_verse"] + 1)
    }) for group in groups)


def classify(row, minimum):
    top = row["hybrid_top5"]
    union = row["fused_union"]
    if top["full_coverage"]:
        if minimum > 5 or not union["full_coverage"]:
            raise ValueError("Inconsistent full coverage")
        return "full"
    if not top["hit"]:
        return row["status"]
    return "partial_top5" if union["full_coverage"] else "partial_candidates"


def group_samples(samples, repeats, categories):
    grouped = defaultdict(list)
    for s in samples:
        if categories.get(s["id"]) != s["category"]:
            raise ValueError("Category mismatch")
        grouped[s["id"]].append(s)
    if set(grouped) != set(categories):
        raise ValueError("ID mismatch")
    for batch in grouped.values():
        if len(batch) != repeats or any(
            len({s[k] for s in batch}) != 1
            for k in ("hit", "reciprocal_rank", "recall", "verse_recall", "full_coverage")
        ):
            raise ValueError("Unstable or incomplete samples")
    return grouped


def analyze(report, categories, minimum):
    meta = report["metadata"]
    expected = dict(split="dev", dataset_sha256=BASE_HASH, questions=28,
                    dense_backend="exact", candidate_k=50, top_k=5, rrf_k=10)
    if any(meta[k] != v for k, v in expected.items()) or meta["repeats"] < 1:
        raise ValueError("Expected v3 dev baseline")
    prefix = report["prefix_evaluation"]
    engines = report["independent_search"]["5"]
    if set(prefix["questions"]) != set(categories) or any(
        prefix["top5_mismatch_ids"][e] or engines[e]["changed_ids"] for e in ENGINES
    ):
        raise ValueError("Inconsistent search runs")
    samples = {e: group_samples(engines[e]["samples"], meta["repeats"], categories)
               for e in ENGINES}
    details = {}
    for qid, category in categories.items():
        depths = prefix["questions"][qid]
        row = depths["50"]
        for e in ENGINES:
            measured = row["hybrid_top5"] if e == "hybrid" else depths["5"][e]
            if any(measured[k] != samples[e][qid][0][k] for k in
                   ("hit", "reciprocal_rank", "recall", "verse_recall", "full_coverage")):
                raise ValueError("Prefix and independent metrics differ")
        details[qid] = {
            "category": category, "outcome": classify(row, minimum[qid]),
            "fusion": row["status"], "min_chunks_estimate": minimum[qid],
            "union_full": row["fused_union"]["full_coverage"],
            "union_full_100": depths["100"]["fused_union"]["full_coverage"],
            "ranks": [row[k]["first_rank"] for k in ("dense", "bm25", "fused_union")],
            "hits": [samples[e][qid][0]["hit"] for e in ENGINES],
        }

    summary = {}
    for category in sorted(set(categories.values())) + ["all"]:
        ids = [i for i, c in categories.items() if category == "all" or c == category]
        summary[category] = {
            "questions": len(ids),
            "outcomes": dict(Counter(details[i]["outcome"] for i in ids)),
            "fusion": dict(Counter(details[i]["fusion"] for i in ids)),
            "over_budget": [i for i in ids if minimum[i] > 5],
            "union_full": sum(details[i]["union_full"] for i in ids),
            "engines": {e: summarize_results([s for i in ids for s in samples[e][i]])
                        for e in ENGINES},
        }
    return {"summary": summary, "questions": details, "repeats": meta["repeats"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stamp", help="YYYYMMDD_HHMMSS_ffffff")
    stamp = parser.parse_args().stamp
    if not re.fullmatch(r"[0-9]{8}_[0-9]{6}_[0-9]{6}", stamp):
        parser.error("Invalid timestamp")
    if hashlib.sha256(DATASET.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("Unexpected dataset version")
    questions, _ = load_evaluation_questions("dev", DATASET)
    categories = {q["id"]: q["category"] for q in questions}
    if (len(questions) != 28 or len(categories) != 28 or set(categories.values()) != CATEGORIES
            or any(not re.fullmatch(r"q[0-9]+", i) for i in categories)):
        raise ValueError("Unexpected dev cohort")
    minimum = {q["id"]: min_chunks(normalize_relevant_groups(relevant_groups=q["relevant_groups"]))
               for q in questions}
    source = RESULTS / f"retriever_comparison_v3_dev_{stamp}.json"
    data = source.read_bytes()
    result = analyze(json.loads(data), categories, minimum)
    result.update(source=source.name, source_sha256=hashlib.sha256(data).hexdigest(),
                  dataset_sha256=BASE_HASH, mode="saved_results", engine_order=ENGINES)
    target = RESULTS / f"failure_analysis_v3_dev_{stamp}.json"
    content = json.dumps(result, indent=2, allow_nan=False)
    if not target.exists():
        with target.open("x", encoding="utf8") as f:
            f.write(content)
    elif target.read_text("utf8") != content:
        raise ValueError("Existing report differs")
    print(target.name)
    for category, s in result["summary"].items():
        n = s["questions"]
        print(category, n, *[round(s["engines"][e]["hit"] * n) for e in ENGINES],
              s["union_full"], s["outcomes"], s["over_budget"])
    for i, r in result["questions"].items():
        if r["outcome"] != "full" or r["fusion"] != "maintained":
            print(i, r["category"], r["outcome"], r["fusion"], r["min_chunks_estimate"],
                  r["union_full"], r["union_full_100"], r["ranks"])


if __name__ == "__main__":
    main()
