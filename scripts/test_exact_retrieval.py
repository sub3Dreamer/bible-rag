from time import perf_counter

from app.rag.retriever import BibleRetriever
from app.rag.exact_retriever import ExactDenseRetriever
from app.rag.bm25_retriever import BM25Retriever
from app.rag.hybrid_retriever import HybridRetriever


QUESTIONS = [
    "성령의 열매는 무엇인가?",
    "염려하지 말라는 말씀은 어디에 있는가?",
    "탕자의 비유는 무엇인가?",
    "믿음과 행함의 관계는 무엇인가?",
    "하나님이 세상을 창조하신 과정은?",
]


def print_results(name, retriever, question, k=5):
    start = perf_counter()

    results = retriever.search(
        question=question,
        translation_id="krv",
        k=k,
    )

    elapsed = (perf_counter() - start) * 1000

    print(f"\n[{name}]")
    print(f"Elapsed: {elapsed:.2f} ms")

    for rank, result in enumerate(results, start=1):
        score = result.get(
            "rrf_score",
            result.get("distance", 0.0),
        )

        print(
            f"{rank}. {result['chunk_id']} "
            f"| score={score:.8f}"
        )


def main():
    start = perf_counter()

    exact = ExactDenseRetriever()

    elapsed = (perf_counter() - start) * 1000

    print("=== Exact Dense Retriever ===")
    print(f"Collection: {exact.collection.name}")
    print(f"Distance metric: {exact.space}")
    print(f"Document count: {exact.count}")
    print(f"Embedding dimension: {exact.dimension}")
    print(f"Initialization: {elapsed:.2f} ms")
    print(
        f"Vector matrix memory: "
        f"{exact.count * exact.dimension * 8 / 1024**2:.2f} MiB"
    )

    ann = BibleRetriever(use_local=True)
    bm25 = BM25Retriever()

    hybrid_ann = HybridRetriever(
        dense_retriever=ann,
        bm25_retriever=bm25,
        candidate_k=100,
        rrf_k=20,
    )

    hybrid_exact = HybridRetriever(
        dense_retriever=exact,
        bm25_retriever=bm25,
        candidate_k=100,
        rrf_k=20,
    )

    retrievers = [
        ("ANN Dense", ann),
        ("Exact Dense", exact),
        ("ANN Hybrid", hybrid_ann),
        ("Exact Hybrid", hybrid_exact),
    ]

    # Warm-up
    for _, retriever in retrievers:
        retriever.search(
            question=QUESTIONS[0],
            translation_id="krv",
            k=5,
        )

    for question in QUESTIONS:
        print("\n" + "=" * 70)
        print(f"Question: {question}")
        print("=" * 70)

        for name, retriever in retrievers:
            print_results(name, retriever, question)


if __name__ == "__main__":
    main()
