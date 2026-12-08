import time

from app.rag.hybrid_retriever import HybridRetriever


QUESTIONS = [
    "여호와는 나의 목자라는 말씀은?",
    "하나님이 세상을 창조하신 과정은?",
    "믿음과 행함의 관계는?",
    "탕자의 비유는 어디에 나오는가?",
]


def main():
    retriever = HybridRetriever()

    print(f"Candidate K: {retriever.candidate_k}")
    print(f"RRF K: {retriever.rrf_k}")

    for question in QUESTIONS:
        print("\n" + "=" * 70)
        print(f"질문: {question}")

        start_time = time.perf_counter()

        results = retriever.search(
            question=question,
            translation_id="krv",
            k=5,
        )

        elapsed = time.perf_counter() - start_time

        print(f"검색 시간: {elapsed:.4f}초")

        print("\n[Hybrid Search Top-5]")

        for rank, chunk in enumerate(results, start=1):
            print(
                f"{rank}. {chunk['chunk_id']} "
                f"(RRF: {chunk['rrf_score']:.6f})"
            )


if __name__ == "__main__":
    main()