"""Offline dev-only fusion of two independent dense rankings with BM25."""
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
import hashlib
import json
import os

import numpy as np

from app.rag.fusion import reciprocal_rank_fusion
from app.rag.hybrid_retriever import HybridRetriever
from scripts.benchmark_e5 import ArrayCollection, DenseEncoder, corpus_digest, peak_mib
from scripts.evaluate_retriever_comparison import BASE_HASH, DATASET, ROOT, benchmark
from scripts.retrieval_evaluation_common import load_evaluation_questions

WEIGHTS = (0.5, 0.5, 1.0)
REPORTS = ("e5_small_dev_20261222_152038_693978", "e5_bge-m3_dev_20261222_154009_168308")


class DualHybrid:
    def __init__(self, small, bge, bm25):
        self.engines = (small, bge, bm25)

    def search(self, question, translation_id="krv", k=5):
        if k <= 0:
            return []
        rankings = [engine.search(question=question, translation_id=translation_id, k=max(50, k))
                    for engine in self.engines]
        return reciprocal_rank_fusion(rankings, k=k, rrf_k=10, weights=WEIGHTS)


def run():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", ANONYMIZED_TELEMETRY="False")
    from sentence_transformers import SentenceTransformer
    from app.ingestion.indexer import create_documents
    from app.rag.bm25_retriever import BM25Retriever
    from app.rag.exact_retriever import ExactDenseRetriever
    from app.rag.local_embeddings import LocalE5Embeddings

    if hashlib.sha256(DATASET.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("Dataset changed")
    questions, _ = load_evaluation_questions("dev", DATASET)
    if len(questions) != 28 or len({q["id"] for q in questions}) != 28:
        raise ValueError("Unexpected dev sample")
    results = DATASET.parent / "results"
    bm25 = BM25Retriever()
    docs = create_documents(bm25.chunks)
    digest = corpus_digest(docs)
    encoders = [LocalE5Embeddings(), DenseEncoder(SentenceTransformer(
        str(ROOT / "models/bge-m3"), device="cpu", local_files_only=True, trust_remote_code=False), "")]
    engines = {}
    previous = {}
    dense = []
    for name, stem, encoder, dim in zip(("small", "bge"), REPORTS, encoders, (384, 1024), strict=True):
        report = json.loads((results / (stem + ".json")).read_text(encoding="utf8"))
        meta = report["metadata"]
        if (meta["corpus_sha256"] != digest or meta["dataset_sha256"] != BASE_HASH
                or meta["index"] != stem + ".npy" or meta["dimension"] != dim):
            raise ValueError("Matrix provenance mismatch")
        matrix = np.load(ROOT / "models/e5-benchmark" / meta["index"], mmap_mode="r", allow_pickle=False)
        if matrix.shape != (len(docs), dim) or matrix.dtype != np.float32:
            raise ValueError("Invalid matrix")
        dense.append(ExactDenseRetriever(ArrayCollection(docs, matrix), encoder))
        engines[name] = HybridRetriever(dense[-1], bm25)
        previous[name] = report["independent_search"]["5"]["hybrid"]["first_run_ids"]
    engines["dual"] = DualHybrid(*dense, bm25)
    data = benchmark(engines, questions, 5, 3)
    for name, ids in previous.items():
        if data[name]["first_run_ids"] != ids:
            raise ValueError("Baseline changed")
    for name, engine in engines.items():
        rows = engine.search("선한 사마리아인 비유를 알려 주세요", k=50)
        data[name]["probe_ranks"] = [i for i, c in enumerate(rows, 1)
            if c["book_id"] == "LUK" and c["chapter"] == 10 and c["start_verse"] <= 37 and c["end_verse"] >= 25]
    now = datetime.now().astimezone()
    out = results / f"dual_hybrid_dev_{now:%Y%m%d_%H%M%S_%f}.json"
    with out.open("x", encoding="utf8") as f:
        json.dump(dict(timestamp=now.isoformat(), dataset_sha256=BASE_HASH, corpus_sha256=digest,
                       reports=REPORTS, weights=WEIGHTS, device="cpu", candidate_k=50, top_k=5,
                       rrf_k=10, repeats=3, warmup=1, peak_mib=peak_mib(), results=data), f, allow_nan=False)
    return out.name, data


if __name__ == "__main__":
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, data = run()
    except Exception as exc:
        raise SystemExit(f"Dual benchmark failed ({type(exc).__name__})") from None
    print(filename)
    for key, result in data.items():
        print(key, result["summary"], result["changed_ids"], result["probe_ranks"])
        for field in ("hit", "full_coverage", "reciprocal_rank"):
            print(field, {x["id"]: round(x[field]-b[field], 4) for x, b in zip(
                result["samples"], data["small"]["samples"], strict=True) if x[field] != b[field]})
