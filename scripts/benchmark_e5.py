"""Offline E5 benchmark. Run each model in a fresh process for peak RSS."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import ctypes
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import os
import platform
import time

import numpy as np

from scripts.evaluate_retriever_comparison import BASE_HASH, DATASET, ROOT, compare
from scripts.retrieval_evaluation_common import load_evaluation_questions

DIMS = {"small": 384, "base": 768}


def peak_mib():
    if os.name != "nt":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if platform.system() == "Darwin" else 1024)

    class Counters(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                    ("peak", ctypes.c_size_t), ("remaining", ctypes.c_size_t * 7)]

    info = Counters()
    info.size = ctypes.sizeof(info)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(info), info.size):
        raise ctypes.WinError()
    return info.peak / 1024**2


class ArrayCollection:
    """Adapt an immutable local matrix to the ExactDenseRetriever collection interface."""
    configuration = {"hnsw": {"space": "l2"}}

    def __init__(self, docs, matrix):
        self.docs = docs
        self.matrix = matrix

    def get(self, include):
        return dict(ids=[d.id for d in self.docs], embeddings=self.matrix,
                    documents=[d.page_content for d in self.docs],
                    metadatas=[d.metadata for d in self.docs])


def build_matrix(docs, encoder, dimension, batch_size=100):
    vectors = np.empty((len(docs), dimension), dtype=np.float32)
    for start in range(0, len(docs), batch_size):
        batch = docs[start:start+batch_size]
        block = np.asarray(encoder.embed_documents([d.page_content for d in batch]), dtype=np.float32)
        if block.shape != (len(batch), dimension) or not np.allclose(
                np.linalg.norm(block, axis=1), 1, atol=1e-4):
            raise ValueError("Unexpected embedding shape or norm")
        vectors[start:start+len(batch)] = block
    return vectors


def corpus_digest(docs):
    digest = hashlib.sha256()
    for d in docs:
        digest.update(json.dumps([d.id, d.metadata, d.page_content], sort_keys=True).encode())
    return digest.hexdigest()


def run(size, *, chunk_config=None):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", ANONYMIZED_TELEMETRY="False")
    from app.ingestion.indexer import create_documents
    from app.rag.bm25_retriever import BM25Retriever
    from app.rag.exact_retriever import ExactDenseRetriever
    from app.rag.local_embeddings import LocalE5Embeddings

    if hashlib.sha256(DATASET.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("Dataset changed")
    questions, _ = load_evaluation_questions("dev", DATASET)
    if len(questions) != 28 or len({q["id"] for q in questions}) != 28:
        raise ValueError("Unexpected dev sample")
    name = "intfloat/multilingual-e5-" + size
    model = str(ROOT / "models/e5-base") if size == "base" else name
    start = time.perf_counter()
    encoder = LocalE5Embeddings(model)
    load_s = time.perf_counter() - start
    if chunk_config is None:
        bm25 = BM25Retriever()
    else:
        from scripts.benchmark_chunking import experiment_chunks
        bm25 = BM25Retriever(chunks=experiment_chunks(*chunk_config))
    docs = create_documents(bm25.chunks)
    if ((chunk_config in (None, (5, 0)) and len(docs) != 6703)
            or len({d.id for d in docs}) != len(docs)):
        raise ValueError("Unexpected corpus")
    digest = corpus_digest(docs)
    now = datetime.now().astimezone()
    stem = f"e5_{size}_dev_{now:%Y%m%d_%H%M%S_%f}"
    if chunk_config is not None:
        stem = f"chunks_{chunk_config[0]}_{chunk_config[1]}_{stem}"
    folder = ROOT / "models/e5-benchmark"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (stem + ".npy")
    start = time.perf_counter()
    matrix = build_matrix(docs, encoder, DIMS[size])
    with path.open("xb") as f:
        np.save(f, matrix, allow_pickle=False)
    build_s = time.perf_counter() - start
    del matrix
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    dense = ExactDenseRetriever(ArrayCollection(docs, matrix), encoder)
    result = compare(dense, bm25, questions)
    if chunk_config is not None:
        from scripts.benchmark_chunking import budget_report
        result["budget"] = budget_report(dense, bm25, questions, result)
    result["metadata"] = dict(
        model=name, device="cpu", dimension=dense.dimension, count=dense.count,
        model_load_s=load_s, build_s=build_s, peak_working_set_mib=peak_mib(),
        index=path.name, index_bytes=path.stat().st_size, corpus_sha256=digest,
        dataset_sha256=BASE_HASH, timestamp=now.isoformat(), split="dev", questions=28,
        dense_backend="exact", space=dense.space, candidate_k=50, rrf_k=10, top_k=5,
        repeats=3, warmup=1, batch_size=100, python=platform.python_version(),
        system=platform.system(), packages={p: version(p) for p in
            ("numpy", "torch", "sentence-transformers", "rank-bm25")})
    if chunk_config is not None:
        result["metadata"].update(chunk_size=chunk_config[0], overlap=chunk_config[1])
    out = DATASET.parent / "results" / (stem + ".json")
    out.parent.mkdir(exist_ok=True)
    with out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return out.name, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=DIMS)
    args = parser.parse_args()
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, report = run(args.size)
    except Exception as exc:
        raise SystemExit(f"Benchmark failed ({type(exc).__name__})") from None
    print(filename, report["metadata"])
    for name, engine in report["independent_search"][5].items():
        print(name, engine["summary"], engine["changed_ids"])
    print("mismatches", report["prefix_evaluation"]["top5_mismatch_ids"])


if __name__ == "__main__":
    main()
