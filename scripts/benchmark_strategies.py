"""Compare dev strategies and evaluate only a frozen selection on held-out data."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
import hashlib
import json
import os
import platform

from app.rag.bm25_retriever import BM25Retriever
from app.rag.concept_retriever import ConceptRetriever
from app.rag.context_expansion import ContextBuilder
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.query_router import QueryRouter
from app.rag.reranker import RerankedRetriever
from scripts.benchmark_bm25_tokenizers import REFERENCE, RESULTS, TOKENIZERS, load_benchmark_inputs
from scripts.benchmark_context import evaluate
from scripts.benchmark_reranker import MODEL
from scripts.evaluate_retriever_comparison import BASE_HASH, ROOT, DATASET, benchmark
from scripts.retrieval_evaluation_common import load_evaluation_questions

# tokenizer, concept tags, routing, cross-encoder depth
CONFIGS = {
    "baseline": ("regex", False, False, 0),
    "bigram": ("bigram", False, False, 0),
    "tags": ("regex", True, False, 0),
    "bigram_tags": ("bigram", True, False, 0),
    "routed_bigram": ("bigram", False, True, 0),
    "routed_tags": ("bigram", True, True, 0),
    "routed_ce10": ("bigram", False, True, 10),
    "routed_ce20": ("bigram", False, True, 20),
    "routed_tags_ce10": ("bigram", True, True, 10),
    "routed_tags_ce20": ("bigram", True, True, 20),
}
MODES = ("top5", "parent")
BUDGET = 2048
FROZEN = (
    "strategies_v3_dev_20261215_095239_090662.json",
    "396d65e55b5a43231185aaa889d6c8fb888359ee935ace7035243eaf01d1910d",
)


def select(results):
    scores = {}
    for name, result in results.items():
        search = result["search"]["summary"]
        for mode, context in result["contexts"].items():
            ctx = context["summary"]
            scores[name, mode] = (
                search["hit"], ctx["full_coverage"], search["mrr"], ctx["verse_recall"],
                -(search["avg_search_ms"] + ctx["avg_search_ms"]),
            )
    return max(scores, key=scores.get)


def test_plan():
    if FROZEN is None:
        raise ValueError("Freeze dev selection first")
    filename, digest = FROZEN
    raw = (RESULTS / filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Dev report changed")
    dev = json.loads(raw)
    name, mode = dev["selection"]
    if (dev["split"] != "dev" or dev["dataset_sha256"] != BASE_HASH
            or dev["budget"] != BUDGET or tuple(dev["configs"][name]) != CONFIGS[name]
            or select(dev["results"]) != (name, mode)):
        raise ValueError("Invalid selection")
    return name, mode


def run(split):
    selected = test_plan() if split == "test" else None
    dense, chunks, questions, excluded, prior = load_benchmark_inputs(REFERENCE)
    plan = dict.fromkeys(CONFIGS, MODES)
    if selected:
        questions, excluded = load_evaluation_questions("test", DATASET)
        if len(questions) != 17 or len({q["id"] for q in questions}) != 17:
            raise ValueError("Unexpected test cohort")
        plan = {"baseline": ("top5",)}
        name, mode = selected
        plan[name] = tuple(dict.fromkeys((*plan.get(name, ()), mode)))

    tokenizer = dense.embeddings.model.tokenizer
    builder = ContextBuilder(chunks, lambda t: len(tokenizer.encode(
        t, add_special_tokens=False, truncation=False)))
    lexical = {}
    model = None
    results = {}
    for name, modes in plan.items():
        token, tags, route, depth = CONFIGS[name]
        if token not in lexical:
            lexical[token] = BM25Retriever(chunks=chunks, tokenizer=TOKENIZERS[token])
        engine = HybridRetriever(dense_retriever=dense, bm25_retriever=lexical[token])
        if tags:
            engine = ConceptRetriever(engine, use_tags=True, decompose=False)
        if depth:
            if model is None:
                from sentence_transformers import CrossEncoder
                path = ROOT / "models" / MODEL.split("/")[-1]
                model = CrossEncoder(str(path), device="cpu", local_files_only=True)
            engine = RerankedRetriever(engine, model, depth)
        if route:
            engine = QueryRouter(engine, lexical[token], chunks)
        retrieval = benchmark({name: engine}, questions, 5, 3)[name]
        ids = retrieval["first_run_ids"]
        if retrieval["changed_ids"]:
            raise ValueError("Unstable ranking")
        if split == "dev" and name == "baseline":
            if ids != prior["independent_search"]["5"]["hybrid"]["first_run_ids"]:
                raise ValueError("Baseline mismatch")
        hits = {i: [{"chunk_id": cid} for cid in ranked] for i, ranked in ids.items()}
        contexts = {m: evaluate(builder, hits, questions, m, BUDGET) for m in modes}
        results[name] = dict(search=retrieval, contexts=contexts)

    if split == "dev":
        selected = select(results)
    now = datetime.now().astimezone()
    report = dict(split=split, selection=selected, frozen=FROZEN if split == "test" else None,
                  configs={n: CONFIGS[n] for n in plan}, results=results, budget=BUDGET,
                  dataset_sha256=BASE_HASH, reference=REFERENCE, repeats=3, warmup=1,
                  questions=len(questions), excluded=excluded, timestamp=now.isoformat(),
                  candidate_k=50, rrf_k=10, top_k=5, device="cpu", python=platform.python_version(),
                  embedding=prior["metadata"]["model"], reranker=MODEL, context_repeats=1)
    target = RESULTS / f"strategies_v3_{split}_{now:%Y%m%d_%H%M%S_%f}.json"
    with target.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return target.name, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args()
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, report = run(args.split)
    except Exception as exc:
        raise SystemExit(f"Strategy benchmark failed ({type(exc).__name__})") from None
    print(filename, report["selection"])
    for name, result in report["results"].items():
        s = result["search"]["summary"]
        print(name, *(round(s[key], 4) for key in
              ("hit", "mrr", "range_recall", "verse_recall", "full_coverage",
               "avg_search_ms", "p50_search_ms", "p95_search_ms")))
        for mode, context in result["contexts"].items():
            c = context["summary"]
            print(mode, *(round(c[key], 4) for key in
                  ("full_coverage", "verse_recall", "avg_tokens", "avg_search_ms")))
