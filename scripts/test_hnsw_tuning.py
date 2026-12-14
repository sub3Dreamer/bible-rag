import json
from pathlib import Path
from time import perf_counter
from datetime import datetime

import chromadb
import numpy as np

from app.rag.local_embeddings import LocalE5Embeddings


ROOT_DIR = Path(__file__).resolve().parents[1]

COLLECTION_NAME = "bible_krv_e5_small_ef500"
DATASET_PATH = ROOT_DIR / "data/evaluation/questions_v3.jsonl"
RESULTS_DIR = ROOT_DIR / "data/evaluation/results"

EF_SEARCH_VALUES = [100, 200, 500, 1000]
TOP_K_VALUES = [5, 10, 100]


def load_questions():
    questions = []

    with DATASET_PATH.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)

            if (
                record["split"] == "dev"
                and record["translation_id"] == "krv"
                and record["answerable"]
            ):
                questions.append(record)

    return questions


def calculate_recall(ann_ids, exact_ids):
    return len(
        set(ann_ids) & set(exact_ids)
    ) / len(exact_ids)


def main():
    client = chromadb.PersistentClient(
        path=str(ROOT_DIR / "data/chroma_local")
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    original_config = collection.configuration
    original_ef = original_config["hnsw"]["ef_search"]

    print("=== HNSW Tuning Experiment ===")
    print("Collection:", collection.name)
    print("Original ef_search:", original_ef)

    if original_config["hnsw"]["space"] != "l2":
        raise ValueError("Expected L2 distance metric.")

    data = collection.get(
        where={"translation_id": "krv"},
        include=["embeddings"],
    )

    order = sorted(
        range(len(data["ids"])),
        key=lambda i: data["ids"][i],
    )

    ids = np.asarray(data["ids"])[order]

    matrix = np.asarray(
        data["embeddings"],
        dtype=np.float64,
    )[order]

    questions = load_questions()
    embeddings = LocalE5Embeddings()

    print("Document count:", len(ids))
    print("Embedding dimension:", matrix.shape[1])
    print("Question count:", len(questions))

    prepared_questions = []

    # Prepare identical query vectors and exact results.
    for question in questions:
        vector = np.asarray(
            embeddings.embed_query(question["question"]),
            dtype=np.float32,
        )

        start = perf_counter()

        distances = np.sum(
            (matrix - vector.astype(np.float64)) ** 2,
            axis=1,
        )

        ranked = np.argsort(
            distances,
            kind="stable",
        )[:max(TOP_K_VALUES)]

        exact_ms = (perf_counter() - start) * 1000

        prepared_questions.append({
            "id": question["id"],
            "question": question["question"],
            "vector": vector.tolist(),
            "exact_ids": ids[ranked].tolist(),
            "exact_ms": exact_ms,
        })

    evaluations = []

    try:
        for ef_search in EF_SEARCH_VALUES:
            print("\n" + "=" * 60)
            print("ef_search:", ef_search)
            print("=" * 60)

            collection.modify(
                configuration={
                    "hnsw": {
                        "ef_search": ef_search,
                    }
                }
            )

            collection = client.get_collection(
                name=COLLECTION_NAME
            )

            actual_ef = collection.configuration[
                "hnsw"
            ]["ef_search"]

            print("Actual ef_search:", actual_ef)

            if actual_ef != ef_search:
                raise RuntimeError(
                    "ef_search configuration mismatch."
                )

            # Warm-up
            collection.query(
                query_embeddings=[
                    prepared_questions[0]["vector"]
                ],
                n_results=max(TOP_K_VALUES),
                where={"translation_id": "krv"},
                include=["distances"],
            )

            records = []

            for question in prepared_questions:
                record = {
                    "id": question["id"],
                    "question": question["question"],
                    "exact_ms": question["exact_ms"],
                    "results": {},
                }

                for k in TOP_K_VALUES:
                    start = perf_counter()

                    result = collection.query(
                        query_embeddings=[
                            question["vector"]
                        ],
                        n_results=k,
                        where={"translation_id": "krv"},
                        include=["distances"],
                    )

                    ann_ms = (
                        perf_counter() - start
                    ) * 1000

                    ann_ids = result["ids"][0]
                    exact_ids = question["exact_ids"][:k]

                    recall = calculate_recall(
                        ann_ids,
                        exact_ids,
                    )

                    record["results"][str(k)] = {
                        "recall": recall,
                        "ann_ms": ann_ms,
                        "ann_ids": ann_ids,
                        "exact_ids": exact_ids,
                        "missing_ids": [
                            chunk_id
                            for chunk_id in exact_ids
                            if chunk_id not in ann_ids
                        ],
                    }

                records.append(record)

            summary = {}

            for k in TOP_K_VALUES:
                results = [
                    record["results"][str(k)]
                    for record in records
                ]

                mean_recall = float(np.mean([
                    result["recall"]
                    for result in results
                ]))

                mean_latency = float(np.mean([
                    result["ann_ms"]
                    for result in results
                ]))

                summary[str(k)] = {
                    "mean_recall": mean_recall,
                    "mean_latency_ms": mean_latency,
                }

                print(
                    f"Recall@{k}: {mean_recall:.4f}"
                    f" | Avg: {mean_latency:.2f} ms"
                )

            evaluations.append({
                "ef_search": ef_search,
                "configuration": collection.configuration,
                "summary": summary,
                "records": records,
            })

    finally:
        # Restore original configuration.
        collection.modify(
            configuration={
                "hnsw": {
                    "ef_search": original_ef,
                }
            }
        )

        collection = client.get_collection(
            name=COLLECTION_NAME
        )

        restored_ef = collection.configuration[
            "hnsw"
        ]["ef_search"]

        print("\n=== Configuration Restored ===")
        print("ef_search:", restored_ef)

        if restored_ef != original_ef:
            raise RuntimeError(
                "Failed to restore original configuration."
            )

    exact_avg_ms = float(np.mean([
        question["exact_ms"]
        for question in prepared_questions
    ]))

    payload = {
        "timestamp": datetime.now().isoformat(),
        "chromadb_version": chromadb.__version__,
        "collection_name": collection.name,
        "collection_id": str(collection.id),
        "document_count": len(ids),
        "embedding_dimension": matrix.shape[1],
        "question_count": len(questions),
        "original_configuration": original_config,
        "restored_configuration": collection.configuration,
        "exact_avg_ms": exact_avg_ms,
        "evaluations": evaluations,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = (
        RESULTS_DIR / f"hnsw_tuning_{timestamp}.json"
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            payload,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\nExact Avg:", f"{exact_avg_ms:.2f} ms")
    print("Saved:", output_path)


if __name__ == "__main__":
    main()