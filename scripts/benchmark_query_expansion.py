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

MODEL = "qwen3.5:9b"
PROMPT = """한국어 개역한글 검색용 질문 분석기입니다. 질문에 답하지 말고 JSON 객체 하나만 출력하세요.
rewrite에는 원래 의도를 유지하며 본문에 등장할 법한 인물, 행동, 구체적 표현으로 바꾼 검색문 한 문장만 쓰세요.
확실하게 특정할 수 있는 대표 본문 한 곳이 있을 때만 reference에 book(영문 대문자 USFM 코드), chapter, start, end(양의 정수, 동일 장)를 넣으세요.
확신이 없거나 성경 밖의 질문이면 reference는 null입니다. 장절이나 사건을 지어내지 마세요."""
OPTIONS = dict(temperature=0, num_ctx=4096, num_predict=256, seed=42)
PROBE = dict(id="probe", question="선한 사마리아인 비유를 알려주세요", answerable=True,
             relevant_verses=[dict(book_id="LUK", chapter=10, start_verse=25, end_verse=37)])


def output_schema(books):
    number = dict(type="integer", minimum=1, maximum=200)
    span = dict(type="object", required=["book", "chapter", "start", "end"],
                properties=dict(book=dict(type="string", enum=books), chapter=number,
                                start=number, end=number), additionalProperties=False)
    return dict(type="object", required=["rewrite", "reference"], additionalProperties=False,
                properties=dict(rewrite=dict(type="string"),
                                reference=dict(anyOf=[span, dict(type="null")])))


REF_PROMPT = """성경 질문에서 가리키는 본문의 위치를 추정하세요. 검색 후보로 가장 유력한 한 곳만 reference에 담으세요.
book은 USFM 책 코드, chapter는 장, start와 end는 같은 장 안의 시작 절과 끝 절입니다.
관련 성경 본문을 특정하기 어렵거나 성경 밖의 질문이면 reference는 null입니다."""


def expand(question, books=None, reference_only=False):
    prompt = REF_PROMPT if reference_only else PROMPT
    fmt = output_schema(books) if books else "json"
    if books:
        prompt += "\n허용되는 성경 책 코드: " + ", ".join(books)
    if reference_only:
        del fmt["properties"]["rewrite"]
        fmt["required"] = ["reference"]
    response = local_api("/api/chat", dict(model=MODEL, stream=False, think=False,
        format=fmt, options=OPTIONS, messages=[dict(role="system", content=prompt),
                                                 dict(role="user", content=question)]))
    try:
        value = json.loads(response["message"]["content"])
    except (KeyError, TypeError, ValueError):
        return "", None, False
    if not isinstance(value, dict):
        return "", None, False
    if reference_only:
        return "", value.get("reference"), "reference" in value
    rewrite = value.get("rewrite")
    valid = isinstance(rewrite, str) and 0 < len(rewrite.strip()) <= 300
    return rewrite.strip() if valid else "", value.get("reference"), valid


def resolve(chunks, ref):
    if not isinstance(ref, dict) or not isinstance(ref.get("book"), str):
        return [], None
    chapter, start, end = (ref.get(key) for key in ("chapter", "start", "end"))
    if not all(type(v) is int and 0 < v <= 200 for v in (chapter, start, end)) or end < start:
        return [], None
    matches = sorted((c for c in chunks if c["translation_id"] == "krv"
                      and c["book_id"] == ref["book"] and c["chapter"] == chapter
                      and c["start_verse"] <= end and c["end_verse"] >= start),
                     key=lambda c: c["start_verse"])
    covered = {i for c in matches for i in range(c["start_verse"], c["end_verse"] + 1)}
    if not set(range(start, end + 1)) <= covered:
        return [], None
    return matches, dict(book_id=ref["book"], chapter=chapter, start_verse=start, end_verse=end)


def prioritize(matches, ranked):
    seen = {c["chunk_id"] for c in matches}
    return (matches + [c for c in ranked if c["chunk_id"] not in seen])[:50]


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
