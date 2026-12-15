"""Compare local pre-generation checks with the corrected human review sample."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import hashlib
import json
import os
import platform
from statistics import mean
from time import perf_counter

from app.rag.sufficiency import PROMPT, assess
from scripts.benchmark_generators import MODELS, local_api, prepare_dev
from scripts.generation_review import BASE_HASH, RESULTS, agreement, manifest, read_review
from scripts.retrieval_evaluation_common import calculate_percentile

REFERENCE = "generators_dev_20261215_112328_114817.combined.json"


def reviewed(ids):
    ref = json.loads((RESULTS / REFERENCE).read_bytes())
    cohort = manifest()["cases"]
    if ref["dataset_sha256"] != BASE_HASH:
        raise ValueError("Dataset mismatch")
    for name, digest in ref["files"].items():
        if hashlib.sha256((RESULTS / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed review")
    sample = {}
    for name in ref["by_session"]:
        rows, labels = read_review(name, cohort)
        original = json.loads((RESULTS / name.replace(".review.jsonl", ".json")).read_bytes())
        if original["retrieval_ids"] != ids:
            raise ValueError("Review retrieval mismatch")
        correction = (RESULTS / name).with_suffix(".corrected.json")
        if correction.name in ref["files"]:
            edit = json.loads(correction.read_bytes())["correction"]
            label = labels[edit["condition"], edit["id"]]
            if edit["field"] != "should_answer" or label["should_answer"] is not edit["original"]:
                raise ValueError("Correction mismatch")
            label["should_answer"] = edit["corrected"]
        for key, label in labels.items():
            sample[key[1]] = label["should_answer"], rows[key]["status"] == "accepted"
    if len(sample) != 20 or agreement(sample.values()) != ref["pooled"]["decision"]:
        raise ValueError("Review mismatch")
    return sample


def summarize(decisions, sample):
    passed = {qid for qid, value in decisions.items() if value == "sufficient"}
    return dict(
        counts=Counter(decisions.values()),
        gate=agreement((expected, qid in passed) for qid, (expected, _) in sample.items()),
        simulated=agreement((expected, accepted and qid in passed)
                            for qid, (expected, accepted) in sample.items()),
        blocked_correct_decisions=sorted(qid for qid, (expected, accepted) in sample.items()
                                         if expected and accepted and qid not in passed),
        blocked_excess=sorted(qid for qid, (expected, accepted) in sample.items()
                              if not expected and accepted and qid not in passed),
    )


def run():
    _, cached, ids = prepare_dev()
    from app.rag.generator import BibleGenerator

    sample = reviewed(ids)
    results = {}
    for model in MODELS:
        llm = BibleGenerator(model_name=model).llm
        local_api("/api/generate", dict(model=model, prompt="", stream=False))
        info = next(m for m in local_api("/api/ps")["models"] if m["name"] == model)
        decisions, times = {}, []
        for item, chunks in cached:
            start = perf_counter()
            decisions[item["id"]] = assess(llm, item["question"], chunks)
            times.append((perf_counter() - start) * 1000)
        summary = summarize(decisions, sample)
        summary.update(avg_ms=mean(times), p50_ms=calculate_percentile(times, 50),
                       p95_ms=calculate_percentile(times, 95),
                       unanswerable=Counter(decisions[q["id"]] for q, _ in cached if not q["answerable"]))
        results[model] = dict(summary=summary, decisions=decisions, digest=info["digest"])
    now = datetime.now().astimezone()
    target = RESULTS / f"sufficiency_dev_{now:%Y%m%d_%H%M%S_%f}.json"
    with target.open("x", encoding="utf8") as out:
        json.dump(dict(results=results, retrieval_ids=ids, dataset_sha256=BASE_HASH,
                       timestamp=now.isoformat(), python=platform.python_version(), split="dev",
                       reference=REFERENCE, repeats=1, temperature=0, top_k=5, candidate_k=50,
                       rrf_k=10, prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(),
                       ollama=local_api("/api/version")["version"]), out, indent=2)
    return target.name, results


if __name__ == "__main__":
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, results = run()
    except Exception as exc:
        raise SystemExit(f"Sufficiency evaluation failed ({type(exc).__name__})") from None
    print(filename)
    for model, result in results.items():
        print(model, result["summary"])
