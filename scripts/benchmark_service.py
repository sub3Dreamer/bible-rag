"""End-to-end default service regression on the pinned dev split."""
import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import hashlib
import json
import os
import platform
from statistics import mean
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
from app.rag.model_config import DEFAULT_MODEL

from app.ingestion.loader import load_jsonl
from app.rag.evaluator import evaluate_question
from scripts.benchmark_bm25_tokenizers import RESULTS, REFERENCE
from scripts.evaluate_retriever_comparison import BASE_HASH, DATASET, gold_for
from scripts.retrieval_evaluation_common import calculate_percentile


def simulate(payload):
    # First numbered document; pass through the real JSON parser and evidence checks.
    text = payload["context"].split("내용: ", 1)[1].split("\n\n[자료 ", 1)[0]
    response = dict(answer="synthetic", source_ids=[1],
                    evidence=[dict(source_id=1, quote=text)])
    return SimpleNamespace(content=json.dumps(response))


def run(live):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", ANONYMIZED_TELEMETRY="False",
                      LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false",
                      LANGCHAIN_TRACING="false", NO_PROXY="127.0.0.1,localhost",
                      no_proxy="127.0.0.1,localhost")
    from app.rag.service import BibleRAG

    if hashlib.sha256(DATASET.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("Dataset changed")
    dev = [q for q in load_jsonl(str(DATASET)) if q["split"] == "dev"]
    prior = json.loads((RESULTS / REFERENCE).read_text(encoding="utf8"))
    expected = prior["independent_search"]["5"]["hybrid"]["first_run_ids"]
    if len(dev) != 30 or {q["id"] for q in dev if q["answerable"]} != set(expected):
        raise ValueError("Unexpected cohort")
    rag = BibleRAG()
    if not live:
        rag.generator.chain = SimpleNamespace(invoke=simulate)
    rows = []
    for item in dev:
        qid = item["id"]
        row = {"id": qid, "answerable": item["answerable"]}
        with patch.object(rag.generator, "generate", wraps=rag.generator.generate) as generate:
            start = perf_counter()
            try:
                response = rag.ask(item["question"], translation_id=item["translation_id"])
            except ValueError as exc:
                if not generate.called:
                    raise
                row["status"] = "invalid_json" if isinstance(exc, json.JSONDecodeError) else "invalid_schema"
            else:
                chunks = response["retrieved_chunks"]
                ids = [p["chunk_id"] for p in chunks]
                if qid in expected and expected[qid] != ids:
                    raise ValueError("Top5 mismatch")
                sources = response["sources"]
                row["source_ids"] = [s["chunk_id"] for s in sources]
                row["status"] = "accepted" if sources else "abstained"
                if item["answerable"]:
                    cited = [p for p in chunks if p["chunk_id"] in row["source_ids"]]
                    row["gold"] = evaluate_question(cited, **gold_for(item))
            row["elapsed_ms"] = (perf_counter() - start) * 1000
        rows.append(row)
    times = [r["elapsed_ms"] for r in rows]
    summary = {str(flag): dict(Counter(r["status"] for r in rows if r["answerable"] == flag))
               for flag in (True, False)}
    summary.update(verified_top5=sum("gold" in r for r in rows),
                   gold_hits=sum(r["gold"]["hit"] for r in rows if "gold" in r),
                   gold_full=sum(r["gold"]["full_coverage"] for r in rows if "gold" in r),
                   avg_ms=mean(times), p50_ms=calculate_percentile(times, 50),
                   p95_ms=calculate_percentile(times, 95))
    now = datetime.now().astimezone()
    mode = "ollama" if live else "mock"
    target = RESULTS / f"service_{mode}_dev_{now:%Y%m%d_%H%M%S_%f}.json"
    with target.open("x", encoding="utf8") as f:
        json.dump(dict(rows=rows, summary=summary, mode=mode, timestamp=now.isoformat(),
                       model=DEFAULT_MODEL if live else None, python=platform.python_version(),
                       dataset_sha256=BASE_HASH, reference=REFERENCE, repeats=1,
                       dense="exact", candidate_k=50, rrf_k=10, top_k=5), f, indent=2)
    return target.name, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ollama", action="store_true")
    args = parser.parse_args()
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            result = run(args.ollama)
    except Exception as exc:
        raise SystemExit(f"Service evaluation failed ({type(exc).__name__})") from None
    print(*result)
