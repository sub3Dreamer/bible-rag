"""Offline question-only expansion. No event catalog or generated text in reports."""
import hashlib
import json
import os
import platform
import sys
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from statistics import mean
from time import perf_counter

from app.rag.evaluator import evaluate_question
from app.rag.fusion import reciprocal_rank_fusion
from scripts.benchmark_generators import BASE_HASH, RESULTS, gold_for, local_api, prepare_dev
from scripts.retrieval_evaluation_common import calculate_percentile

from app.rag.query_expansion import MODEL, OPTIONS, PROMPT, REF_PROMPT, expand as request_hint, prioritize, resolve

PROBE = dict(id="probe", question="선한 사마리아인 비유를 알려주세요", answerable=True,
             relevant_verses=[dict(book_id="LUK", chapter=10, start_verse=25, end_verse=37)])


def expand(question, books=None, reference_only=False):
    return request_hint(question, books, reference_only, local_api=local_api)


def measure(engine, item, books=None, reference_only=False):
    q = item["question"]
    t = perf_counter()
    base = engine.search(q, k=50)
    b = perf_counter()
    rewrite, ref, valid = expand(q, books, reference_only)
    g = perf_counter()
    rewritten = engine.search(rewrite, k=50) if rewrite else base
    r = perf_counter()
    fused = reciprocal_rank_fusion([base, rewritten], k=50, rrf_k=10)
    f = perf_counter()
    matches, span = resolve(engine.bm25_retriever.chunks, ref)
    guided = prioritize(matches, fused)
    end = perf_counter()
    record = dict(id=item["id"], valid=valid, proposed=ref is not None, span=span,
                  llm_ms=(g-b)*1000, paths={})
    if item["answerable"]:
        record["reference"] = evaluate_question([span] if span else [], **gold_for(item))
    for name, chunks, elapsed in (("base", base, b-t), ("rewrite", rewritten, r-b),
                                  ("fusion", fused, f-t), ("guided", guided, end-t)):
        if reference_only and name in ("rewrite", "fusion"):
            continue
        row = dict(ms=elapsed*1000, ids=[c["chunk_id"] for c in chunks[:5]])
        if item["answerable"]:
            row.update(evaluate_question(chunks[:5], **gold_for(item)))
            row["hit50"] = evaluate_question(chunks, **gold_for(item))["hit"]
        record["paths"][name] = row
    return record


def summary(rows):
    dev = [x for x in rows if "reference" in x]
    result = {}
    for name in dev[0]["paths"]:
        data = [x["paths"][name] for x in dev]
        times = [x["ms"] for x in data]
        result[name] = {key: round(mean(x[key] for x in data), 4) for key in
                        ("hit", "reciprocal_rank", "recall", "verse_recall", "full_coverage", "hit50")}
        result[name]["ms"] = [round(v, 2) for v in (mean(times), calculate_percentile(times, 50),
                                                    calculate_percentile(times, 95))]
        for delta in (-1, 1):
            result[name][str(delta)] = [x["id"] for x in dev if
                x["paths"][name]["hit"] - x["paths"]["base"]["hit"] == delta]
    result["refs"] = [sum(x["proposed"] for x in dev), sum(bool(x["span"]) for x in dev),
                      sum(x["reference"]["hit"] for x in dev), sum(x["reference"]["full_coverage"] for x in dev)]
    result["negative_refs"] = sum(x["proposed"] for x in rows if "reference" not in x)
    result["invalid"] = sum(not x["valid"] for x in rows)
    return result


def run(structured=False, reference_only=False):
    structured = structured or reference_only
    rag, cached, ids = prepare_dev()
    engine = rag.retriever
    books = sorted({c["book_id"] for c in engine.bm25_retriever.chunks}) if structured else None
    expand("검색 준비", books, reference_only)
    info = next(x for x in local_api("/api/ps")["models"] if x["name"] == MODEL)
    report = dict(model=MODEL, digest=info["digest"], options=OPTIONS, think=False,
                  ollama=local_api("/api/version")["version"], python=platform.python_version(),
                  dataset=BASE_HASH, reference_only=reference_only,
                  prompt_sha256=hashlib.sha256((REF_PROMPT if reference_only else PROMPT).encode()).hexdigest(),
                  books=books, structured=structured, candidate_k=50, rrf_k=10, top_k=5, runs=[])
    for _ in range(2):
        probe = measure(engine, PROBE, books, reference_only)
        rows = [measure(engine, q, books, reference_only) for q, _ in cached]
        if any(x["paths"]["base"]["ids"] != ids[x["id"]] for x in rows):
            raise ValueError("baseline changed")
        report["runs"].append(dict(probe=probe, rows=rows, summary=summary(rows)))
    first, second = report["runs"]
    report["rank_changes"] = {name: [a["id"] for a,b in zip(first["rows"], second["rows"])
                              if a["paths"][name]["ids"] != b["paths"][name]["ids"]]
                              for name in probe["paths"]}
    path = RESULTS / f"query_expansion_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    with path.open("x", encoding="utf8") as out:
        json.dump(report, out, indent=2)
    return path.name, report


if __name__ == "__main__":
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, report = run("--structured" in sys.argv, "--reference-only" in sys.argv)
    except Exception as exc:
        raise SystemExit(f"Expansion failed: {type(exc).__name__}") from None
    print(filename, report["rank_changes"])
    for trial in report["runs"]:
        p = trial["probe"]
        print(p["span"], {name: (x["hit50"], x["hit"], x["full_coverage"], x["verse_recall"])
                          for name, x in p["paths"].items()})
        print(trial["summary"])
