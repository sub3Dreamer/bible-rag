"""Replay the historical 3B service against the pinned stage 8-6 dev run."""
from contextlib import redirect_stderr, redirect_stdout
import json
import os
from statistics import mean
import sys
from time import perf_counter

from scripts.benchmark_integrated import (
    BASE_HASH, RESULTS, calculate_percentile, local_api, measure, prepare_dev, review, summarize,
)
from scripts.check_api import LocalSocketAudit

REFERENCE = "integrated_dev_20261215_154408_230833.json"
MODEL = "qwen2.5:3b"


def changes(previous, current):
    old = {r["id"]: r for r in previous}
    new = {r["id"]: r for r in current}
    if old.keys() != new.keys() or len(old) != len(previous) or len(new) != len(current):
        raise ValueError("Unpaired dev rows")
    fields = ("answerable", "retrieval_ids", "retrieval", "status", "source_ids", "gold", "verdict")
    return {field: sorted(i for i in old if old[i].get(field) != new[i].get(field))
            for field in fields}


def run():
    baseline = json.loads((RESULTS / REFERENCE).read_text(encoding="utf8"))
    config = dict(dataset_sha256=BASE_HASH, split="dev", top_k=5, candidate_k=50,
                  rrf_k=10, temperature=0, repeats=1)
    if any(baseline[k] != v for k, v in config.items()):
        raise ValueError("Reference configuration mismatch")
    reference = baseline["results"][MODEL]
    previous = reference["rows"]["baseline"]
    service, dev, expected = prepare_dev()
    from app.rag.generator import BibleGenerator
    service.generator = BibleGenerator(model_name=MODEL)
    local_api("/api/generate", dict(model=MODEL, prompt="", stream=False))
    info = next(m for m in local_api("/api/ps")["models"] if m["name"] == MODEL)
    if info["digest"] != reference["digest"] or service.generator.llm.model != MODEL:
        raise ValueError("Model mismatch")
    rows, pending, times = [], [], []
    for item, _ in dev:
        if item["answerable"]:
            start = perf_counter()
            chunks = service.retriever.search(item["question"], translation_id=item["translation_id"], k=5)
            times.append((perf_counter() - start) * 1000)
            if [c["chunk_id"] for c in chunks] != expected[item["id"]]:
                raise ValueError("Search drift")
        rows.append(measure(service, service, item, pending))
    review(local_api, pending)
    return dict(search_ms=[mean(times), calculate_percentile(times, 50), calculate_percentile(times, 95)],
                previous=reference["summary"]["baseline"], current=summarize(rows),
                changed=changes(previous, rows))


if __name__ == "__main__":
    audit = LocalSocketAudit()
    sys.addaudithook(audit)
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            result = run()
            if audit.counts["blocked"]:
                raise PermissionError
    except Exception as exc:
        raise SystemExit(f"Regression check failed ({type(exc).__name__}) {audit.counts}") from None
    print(json.dumps(result, allow_nan=False))
    if any(result["changed"].values()):
        raise SystemExit("Dev differences require review")
