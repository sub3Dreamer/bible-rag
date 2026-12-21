"""Offline experiment only. Does not select or activate a service configuration."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import json
import os
import platform

from app.rag.event_hybrid import EventChunks, EventHybrid
from app.rag.event_retriever import EventRetriever
from scripts import benchmark_strategies as s
from scripts.benchmark_events import EXPORT, FINGERPRINT, Review, WORK, cohort, load_notes
from scripts.benchmark_event_routing import cases_for


def check_routing(catalog, embeddings):
    cases = cases_for(catalog, embeddings, s.TOKENIZERS["bigram"])
    wrong = correct = negative = 0
    for engine, kind, query, expected in cases:
        selected = engine.select(query, "phrasing")
        negative += expected is None
        if selected:
            if selected[0].event_id == expected:
                correct += 1
            else:
                wrong += 1
    return dict(correct=correct, wrong=wrong, negative=negative)


def compare(base, candidate):
    baseline = base["summary"]
    current = candidate["summary"]
    rows = {r["id"]: r for r in candidate["samples"]}
    old = {r["id"]: r for r in base["samples"]}
    protected = {"reference_lookup", "direct_quote"}
    return dict(
        deltas={key: current[key]-baseline[key] for key in baseline if key != "count"},
        changed=[i for i in old if base["first_run_ids"][i] != candidate["first_run_ids"][i]],
        lost=[i for i in old if old[i]["hit"] and not rows[i]["hit"]],
        rank_loss=[i for i, r in old.items() if r["category"] in protected and
                   (rows[i]["first_rank"] or 6) > (r["first_rank"] or 6)],
        p95_ratio=current["p95_search_ms"]/baseline["p95_search_ms"])


def engines(dense, chunks, mapping):
    from sentence_transformers import CrossEncoder
    regex = s.BM25Retriever(chunks=chunks)
    bigram = s.BM25Retriever(chunks=chunks, tokenizer=s.TOKENIZERS["bigram"])
    base = s.HybridRetriever(dense, regex)
    big = s.HybridRetriever(dense, bigram)
    model = CrossEncoder(str(s.ROOT / "models" / s.MODEL.split("/")[-1]),
                         device="cpu", local_files_only=True)
    def fixed(engine):
        return s.QueryRouter(s.RerankedRetriever(engine, model, 10), bigram, chunks)
    return dict(baseline=base, fixed=fixed(big), bigram=big,
                route=EventHybrid(base, mapping, "route"),
                rrf=EventHybrid(base, mapping, "rrf"),
                weighted=EventHybrid(base, mapping, "weighted"),
                expand=EventHybrid(base, mapping, "expand"),
                bigram_weighted=EventHybrid(big, mapping, "weighted"),
                fixed_weighted=fixed(EventHybrid(big, mapping, "weighted")))


def run(split):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", ANONYMIZED_TELEMETRY="False")
    review = Review()
    catalog, stats = cohort(review, EXPORT.read_bytes(), load_notes(review.key))
    dense, chunks, dev, _, prior = s.load_benchmark_inputs(s.REFERENCE)
    events = EventRetriever(catalog, dense.embeddings, s.TOKENIZERS["bigram"])
    mapping = EventChunks(events, chunks, catalog.reviewed)
    checks = check_routing(catalog, dense.embeddings)
    if split == "catalog":
        # Construction smoke test only. Never mix these with dev results.
        cases = [dict(id=e.event_id, category="title", question=e.title, translation_id="krv",
                      relevant_verses=[span.model_dump() for span in e.passage_ranges])
                 for e in catalog.reviewed]
    else:
        cases = dev
    matches = {q["id"]: mapping.match(q["question"]) for q in cases}
    strategies = engines(dense, chunks, mapping)
    results = {}
    path = WORK / f"event_hybrid_{split}_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    checkpoints = path.with_suffix(".parts")
    checkpoints.mkdir()
    tokenizer = dense.embeddings.model.tokenizer
    builder = s.ContextBuilder(chunks, lambda t: len(tokenizer.encode(
        t, add_special_tokens=False, truncation=False)))
    for name, engine in strategies.items():
        result = s.benchmark({name: engine}, cases, 5, 3)[name]
        results[name] = result
        ids = result["first_run_ids"]
        if split == "dev" and name == "baseline" and ids != prior["independent_search"]["5"]["hybrid"]["first_run_ids"]:
            raise ValueError("Baseline mismatch")
        hits = {i: [{"chunk_id": cid} for cid in ordered] for i, ordered in ids.items()}
        result["parent"] = s.evaluate(builder, hits, cases, "parent", s.BUDGET)["summary"]
        result["vs_base"] = compare(results["baseline"], result)
        with (checkpoints / f"{name}.json").open("x", encoding="utf8") as out:
            json.dump(dict(split=split, export=FINGERPRINT, strategy=name, result=result),
                      out, allow_nan=False)
    for result in results.values():
        result["vs_fixed"] = compare(results["fixed"], result)
    report = dict(split=split, results=results, matches=matches, checks=checks,
                  export=FINGERPRINT, cohort=stats, dataset=s.BASE_HASH if split == "dev" else FINGERPRINT,
                  reference=s.REFERENCE, model=prior["metadata"]["model"], reranker=s.MODEL,
                  python=platform.python_version(), device="cpu", repeats=3, warmup=1,
                  candidate_k=50, rrf_k=10, event_weight=1.5, top_k=5, budget=s.BUDGET)
    with path.open("x", encoding="utf8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
    return path.name, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("catalog", "dev"), required=True)
    args = parser.parse_args()
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, report = run(args.split)
    except Exception as exc:
        raise SystemExit(f"Event hybrid failed ({type(exc).__name__})") from None
    print(filename, report["checks"], sum(bool(v) for v in report["matches"].values()))
    for name, r in report["results"].items():
        print(name, *(round(r["summary"][k], 4) for k in (
            "hit", "mrr", "range_recall", "verse_recall", "full_coverage",
            "avg_search_ms", "p50_search_ms", "p95_search_ms")),
            round(r["parent"]["full_coverage"], 4), len(r["changed_ids"]),
            r["vs_base"]["lost"], r["vs_base"]["rank_loss"])
