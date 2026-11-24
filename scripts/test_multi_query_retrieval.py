
import time

from langchain_ollama import ChatOllama

from app.rag.retriever import BibleRetriever
from app.rag.bm25_retriever import BM25Retriever
from app.rag.fusion import reciprocal_rank_fusion
from app.utils.bible_verse import get_verses_by_chunk_id

from scripts.test_concept_expansion_v2 import (
    expand_query,
    is_relevant,
)


QUESTIONS = [
    ("여호와는 나의 목자라는 말씀은?", "PSA", 23, 1, 1),
    ("탕자의 비유는 어디에 나오는가?", "LUK", 15, 11, 32),
    ("삼위일체와 관련된 성경 말씀은?", "MAT", 28, 19, 19),
]

CANDIDATE_K = 50
TOP_K = 5
RRF_K = 60


def search_hybrid(dense, bm25, question):
    dense_results = dense.search(
        question=question,
        translation_id="krv",
        k=CANDIDATE_K,
    )

    bm25_results = bm25.search(
        question=question,
        translation_id="krv",
        k=CANDIDATE_K,
    )

    return reciprocal_rank_fusion(
        result_lists=[dense_results, bm25_results],
        k=CANDIDATE_K,
        rrf_k=RRF_K,
    )


def combine_results(original_results, expanded_results):
    return reciprocal_rank_fusion(
        result_lists=[original_results, expanded_results],
        k=CANDIDATE_K,
        rrf_k=RRF_K,
    )


def get_relevant_rank(results, book, chapter, start, end):
    for rank, result in enumerate(results, start=1):
        if is_relevant(
            result["chunk_id"],
            book,
            chapter,
            start,
            end,
        ):
            return rank, result["chunk_id"]

    return None, None


def print_results(label, results, book, chapter, start, end):
    rank, chunk_id = get_relevant_rank(
        results, book, chapter, start, end
    )

    print(f"\n[{label}]")

    if rank is None:
        print("정답 청크 미검색")
        print("Hit@5: False")
    else:
        print(f"정답 순위: {rank}")
        print(f"정답 청크: {chunk_id}")
        print(f"Hit@5: {rank <= TOP_K}")

    print("\nTop-5:")
    for index, result in enumerate(results[:TOP_K], start=1):
        print(f"{index}. {result['chunk_id']}")

def weighted_rrf(
    original_results,
    expanded_results,
    original_weight=3.0,
    expanded_weight=1.0,
    k=50,
    rrf_k=60,
):
    scores = {}
    documents = {}

    for results, weight in [
        (original_results, original_weight),
        (expanded_results, expanded_weight),
    ]:
        for rank, result in enumerate(results, start=1):
            chunk_id = result["chunk_id"]

            scores[chunk_id] = (
                scores.get(chunk_id, 0.0)
                + weight / (rrf_k + rank)
            )

            if chunk_id not in documents:
                documents[chunk_id] = result

    ranked_ids = sorted(
        scores,
        key=lambda chunk_id: scores[chunk_id],
        reverse=True,
    )

    return [
        documents[chunk_id]
        for chunk_id in ranked_ids[:k]
    ]

def main():
    dense = BibleRetriever(use_local=True)
    bm25 = BM25Retriever()

    llm = ChatOllama(
        model="qwen2.5:3b",
        temperature=0,
        format="json",
    )

    for question, book, chapter, start, end in QUESTIONS:
        print("\n" + "=" * 70)
        print(f"원본 질문: {question}")

        # 1. 원본 검색
        original_results = search_hybrid(
            dense, bm25, question
        )

        # 2. 자동 질문 확장
        start_time = time.perf_counter()

        expanded_query, is_valid = expand_query(
            llm, question
        )

        elapsed = time.perf_counter() - start_time

        print(f"확장 질문: {expanded_query}")
        print(f"확장 유효성: {is_valid}")
        print(f"생성 시간: {elapsed:.2f}초")

        # 3. 확장 검색 및 결과 결합
        if is_valid:
            expanded_results = search_hybrid(
                dense, bm25, expanded_query
            )

            combined_results = combine_results(
                original_results,
                expanded_results,
            )
        else:
            expanded_results = []
            combined_results = original_results

        # 4. 정답 구절 출력
        answer_id = f"krv:{book}:{chapter}:{start}-{end}"

        print("\n[평가 기준 정답 구절]")
        print(get_verses_by_chunk_id(answer_id))

        # 5. 비교 출력
        print_results(
            "원본 Hybrid",
            original_results,
            book, chapter, start, end,
        )

        if is_valid:
            print_results(
                "확장 Hybrid",
                expanded_results,
                book, chapter, start, end,
            )

        print_results(
            "Multi-Query RRF",
            combined_results,
            book, chapter, start, end,
        )

        print("\n[가중치별 Multi-Query RRF 비교]")

        for weight in [1.0, 2.0, 3.0, 5.0]:
            weighted_results = weighted_rrf(
                original_results,
                expanded_results,
                original_weight=weight,
                expanded_weight=1.0,
            )

            rank, chunk_id = get_relevant_rank(
                weighted_results,
                book, chapter, start, end,
            )

            print(
                f"원본:확장 = {weight:.0f}:1 "
                f"| 정답 순위: {rank if rank else '미검색'} "
                f"| Hit@5: {rank is not None and rank <= TOP_K}"
            )


if __name__ == "__main__":
    main()
