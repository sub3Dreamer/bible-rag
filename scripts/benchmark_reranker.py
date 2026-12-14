"""Local CPU evaluation of fixed Hybrid prefixes and independently timed reranking."""
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
from importlib.metadata import version
import json
import os
import platform

from app.rag.bm25_retriever import BM25Retriever
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.reranker import RerankedRetriever
from app.rag.retrieval_diagnostics import measure
from scripts.benchmark_bm25_tokenizers import REFERENCE, RESULTS, load_benchmark_inputs
from scripts.evaluate_retriever_comparison import BASE_HASH, ROOT, benchmark, gold_for, search

MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
DEPTHS = (10, 20, 50)


def run():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", ANONYMIZED_TELEMETRY="False")
    from sentence_transformers import CrossEncoder
    local = ROOT / "models" / MODEL.split("/")[-1]
    model = CrossEncoder(str(local) if local.is_dir() else MODEL, device="cpu", local_files_only=True)
    dense, chunks, questions, _, prior = load_benchmark_inputs(REFERENCE)
    hybrid = HybridRetriever(dense_retriever=dense, bm25_retriever=BM25Retriever(chunks=chunks))
    results = benchmark({"baseline": hybrid}, questions, 5, 3)
    baseline = results["baseline"]["first_run_ids"]
    if baseline != prior["independent_search"]["5"]["hybrid"]["first_run_ids"]:
        raise ValueError("Baseline mismatch")
    candidates = {}
    for q in questions:
        rows, _ = search(hybrid, q, max(DEPTHS))
        if [p["chunk_id"] for p in rows[:5]] != baseline[q["id"]]:
            raise ValueError("Prefix mismatch")
        candidates[q["id"]] = {k: measure(rows[:k], gold_for(q)) for k in DEPTHS}
    for depth in DEPTHS:
        engine = RerankedRetriever(hybrid, model, depth)
        results.update(benchmark({depth: engine}, questions, 5, 3))
    now = datetime.now().astimezone()
    report = dict(results=results, candidates=candidates, dataset_sha256=BASE_HASH,
                  reference=REFERENCE, split="dev", repeats=3, top_k=5, candidate_k=50,
                  rrf_k=10, warmup=1, timestamp=now.isoformat(), python=platform.python_version(),
                  model=MODEL, device="cpu", tokenizer="regex", batch_size=8,
                  embedding=prior["metadata"]["model"], depths=DEPTHS,
                  packages={p: version(p) for p in ("torch", "sentence-transformers", "numpy")})
    target = RESULTS / f"rerank_v3_dev_{now:%Y%m%d_%H%M%S_%f}.json"
    with target.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return target.name, results


if __name__ == "__main__":
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, results = run()
    except Exception as exc:
        raise SystemExit(f"Reranking failed ({type(exc).__name__})") from None
    print(filename)
    for name, result in results.items():
        print(name, result["summary"], result["changed_ids"])
        for key in ("hit", "full_coverage"):
            before, after = ({s["id"] for s in r["samples"] if s[key]}
                             for r in (results["baseline"], result))
            print(key, sorted(after-before), sorted(before-after))
