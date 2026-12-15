"""Paired local evaluation of one-shot extractive recovery on dev."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import json
import os
import platform
from statistics import mean
from time import perf_counter

from app.rag.evaluator import evaluate_question
from app.rag.recovery import eligible, recover
from scripts.benchmark_generators import BASE_HASH, MODELS, RESULTS, gold_for, local_api, prepare_dev
from scripts.benchmark_sufficiency import reviewed
from scripts.retrieval_evaluation_common import calculate_percentile

GATE = "sufficiency_dev_20261215_151222_338561.json"
TARGETS = ("q001", "q012", "q020", "q021", "q028")


def evaluate(service, item, chunks):
    row = dict(id=item["id"], answerable=item["answerable"], retry_ms=0.0)
    start = perf_counter()
    question = item["question"]
    try:
        generation = service.generate_answer(question, chunks)
    except ValueError:
        row["status"] = "invalid_generation"
    else:
        response = service.verified_response(question, chunks, generation)
        if response["sources"]:
            row["status"] = "accepted"
        elif not eligible(generation, chunks):
            row["status"] = "ineligible"
        else:
            retry = perf_counter()
            status, verses, _ = recover(service, question, chunks, generation)
            row.update(status=status, retry_ms=(perf_counter() - retry) * 1000)
            if verses:
                row["verse_ids"] = [(v["chunk_id"], v["start_verse"]) for v in verses]
                if item["answerable"]:
                    row["gold"] = evaluate_question(verses, **gold_for(item))
    row["elapsed_ms"] = (perf_counter() - start) * 1000
    return row


def summarize(rows, gates, sample):
    times = [r["elapsed_ms"] for r in rows]
    recovered = [r for r in rows if r["status"] == "recovered"]
    return dict(
        counts=Counter(r["status"] for r in rows),
        targets={r["id"]: r["status"] for r in rows if r["id"] in TARGETS},
        preblocked=[qid for qid in TARGETS if gates[qid] != "sufficient"],
        recovered_after_gate=[r["id"] for r in recovered if gates[r["id"]] == "sufficient"],
        hits=sum(r["gold"]["hit"] for r in recovered if r["answerable"]),
        full=sum(r["gold"]["full_coverage"] for r in recovered if r["answerable"]),
        human_insufficient=[r["id"] for r in recovered if r["id"] in sample and not sample[r["id"]][0]],
        unanswerable=Counter(r["status"] for r in rows if not r["answerable"]),
        avg_ms=mean(times), p50_ms=calculate_percentile(times, 50),
        p95_ms=calculate_percentile(times, 95), avg_added_ms=mean(r["retry_ms"] for r in rows))


def run():
    service, cached, ids = prepare_dev()
    from app.rag.generator import BibleGenerator

    sample = reviewed(ids)
    prior = json.loads((RESULTS / GATE).read_bytes())
    if prior["dataset_sha256"] != BASE_HASH or prior["retrieval_ids"] != ids:
        raise ValueError("Changed retrieval")
    results = {}
    for model in MODELS:
        service.generator = BibleGenerator(model_name=model)
        local_api("/api/generate", dict(model=model, prompt="", stream=False))
        info = next(m for m in local_api("/api/ps")["models"] if m["name"] == model)
        previous = prior["results"][model]
        if info["digest"] != previous["digest"]:
            raise ValueError("Model changed")
        rows = [evaluate(service, item, chunks) for item, chunks in cached]
        results[model] = dict(rows=rows, digest=info["digest"],
                              summary=summarize(rows, previous["decisions"], sample))
    now = datetime.now().astimezone()
    target = RESULTS / f"recovery_dev_{now:%Y%m%d_%H%M%S_%f}.json"
    with target.open("x", encoding="utf8") as out:
        json.dump(dict(results=results, retrieval_ids=ids, timestamp=now.isoformat(),
                       gate_replay=GATE, dataset_sha256=BASE_HASH, split="dev", repeats=1,
                       temperature=0, python=platform.python_version(), top_k=5, candidate_k=50,
                       rrf_k=10, ollama=local_api("/api/version")["version"]), out, indent=2)
    return target.name, results


if __name__ == "__main__":
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, results = run()
    except Exception as exc:
        raise SystemExit(f"Recovery evaluation failed ({type(exc).__name__})") from None
    print(filename)
    for model, result in results.items():
        print(model, result["summary"])
