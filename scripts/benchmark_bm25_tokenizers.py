"""Offline comparison using the existing 5-verse E5-small benchmark matrix."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from functools import partial
import hashlib
from importlib.metadata import version
import json
import os
import time
import re

from app.rag.bm25_retriever import BM25Retriever, tokenize
from scripts.evaluate_retriever_comparison import BASE_HASH, DATASET, ROOT, compare
from scripts.retrieval_evaluation_common import load_evaluation_questions


REFERENCE = "chunks_5_0_e5_small_dev_20261214_164203_839362.json"
RESULTS = DATASET.parent / "results"


def ngrams(text, n, *, retain_words=False):
    tokens = []
    for word in tokenize(text):
        if not re.fullmatch(r"[가-힣]+", word) or len(word) < n:
            tokens.append(word)
            continue
        if retain_words:
            tokens.append(word)
        tokens.extend(f"{n}:{word[i:i+n]}" for i in range(len(word) - n + 1))
    return tokens


TOKENIZERS = {
    "regex": tokenize,
    "bigram": partial(ngrams, n=2),
    "trigram": partial(ngrams, n=3),
    "regex_bigram": partial(ngrams, n=2, retain_words=True),
}


def load_benchmark_inputs(reference):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", ANONYMIZED_TELEMETRY="False")
    import numpy as np
    from app.ingestion.indexer import create_documents
    from app.ingestion.loader import load_jsonl
    from app.rag.exact_retriever import ExactDenseRetriever
    from app.rag.local_embeddings import LocalE5Embeddings
    from scripts.benchmark_e5 import ArrayCollection, corpus_digest

    if hashlib.sha256(DATASET.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("Dataset changed")
    questions, excluded = load_evaluation_questions("dev", DATASET)
    if len(questions) != 28 or len({q["id"] for q in questions}) != 28:
        raise ValueError("Unexpected dev cohort")
    prior = json.loads((RESULTS / reference).read_text(encoding="utf8"))
    meta = prior["metadata"]
    if (meta["dataset_sha256"] != BASE_HASH or (meta["chunk_size"], meta["overlap"]) != (5, 0)
            or meta["model"] != "intfloat/multilingual-e5-small" or meta["space"] != "l2"
            or not re.fullmatch(r"chunks_5_0_e5_small_dev_[0-9_]+\.npy", meta["index"])):
        raise ValueError("Unexpected reference")
    chunks = load_jsonl(str(ROOT / "data/processed/krv_chunks.jsonl"))
    docs = create_documents(chunks)
    if corpus_digest(docs) != meta["corpus_sha256"]:
        raise ValueError("Corpus does not match matrix")
    path = ROOT / "models/e5-benchmark" / meta["index"]
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    if matrix.shape != (6703, 384):
        raise ValueError("Unexpected matrix shape")
    dense = ExactDenseRetriever(ArrayCollection(docs, matrix), LocalE5Embeddings())
    return dense, chunks, questions, excluded, prior


def run(reference):
    dense, chunks, questions, excluded, prior = load_benchmark_inputs(reference)
    meta = prior["metadata"]
    experiments = {}
    for name, tokenizer in TOKENIZERS.items():
        start = time.perf_counter()
        bm25 = BM25Retriever(chunks=chunks, tokenizer=tokenizer)
        build_ms = (time.perf_counter() - start) * 1000
        result = compare(dense, bm25, questions)
        top = result["independent_search"][5]
        if any(e["changed_ids"] for e in top.values()) or any(
                result["prefix_evaluation"]["top5_mismatch_ids"].values()):
            raise ValueError("Unstable results")
        for engine in (top if name == "regex" else ("dense",)):
            if top[engine]["first_run_ids"] != prior["independent_search"]["5"][engine]["first_run_ids"]:
                raise ValueError("Reference search mismatch")
        result["bm25_build_ms"] = build_ms
        result["bm25_tokens"] = sum(map(len, bm25.tokenized_corpus))
        experiments[name] = result
        del bm25

    now = datetime.now().astimezone()
    report = {
        "metadata": dict(reference=reference, dataset_sha256=BASE_HASH,
                         corpus_sha256=meta["corpus_sha256"], split="dev", questions=28,
                         excluded=excluded, chunk_size=5, overlap=0, candidate_k=50,
                         rrf_k=10, top_k=5, model=meta["model"], device="cpu",
                         timestamp=now.isoformat(), repeats=3, warmup=1,
                         packages={p: version(p) for p in
                                   ("numpy", "torch", "sentence-transformers", "rank-bm25")}),
        "experiments": experiments,
    }
    target = RESULTS / f"bm25_tokenizers_v3_dev_{now:%Y%m%d_%H%M%S_%f}.json"
    with target.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return target.name, experiments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default=REFERENCE)
    args = parser.parse_args()
    if not re.fullmatch(r"chunks_5_0_e5_small_dev_[0-9_]+\.json", args.reference):
        parser.error("Expected a 5-verse benchmark result filename")
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, experiments = run(args.reference)
    except Exception as exc:
        raise SystemExit(f"Tokenizer benchmark failed ({type(exc).__name__})") from None
    print(filename)
    for name, result in experiments.items():
        print(name, result["bm25_tokens"], round(result["bm25_build_ms"], 2))
        for engine in ("bm25", "hybrid"):
            print(engine, result["independent_search"][5][engine]["summary"])


if __name__ == "__main__":
    main()
