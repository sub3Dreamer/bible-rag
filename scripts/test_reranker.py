import time

from sentence_transformers import CrossEncoder

from app.rag.retriever import BibleRetriever
from app.rag.bm25_retriever import BM25Retriever
from app.rag.fusion import reciprocal_rank_fusion


QUESTIONS = [
    ("여호와는 나의 목자라는 말씀은?", "PSA", 23, 1, 1),
    ("탕자의 비유는 어디에 나오는가?", "LUK", 15, 11, 32),
]

MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
CANDIDATE_K = 50
RRF_K = 60
RERANK_TOP_K = 50


def is_relevant(chunk_id, book, chapter, start, end):
    _, chunk_book, chunk_chapter, verse_range = chunk_id.split(":")
    chunk_start, chunk_end = map(int, verse_range.split("-"))

    return (
        chunk_book == book
        and int(chunk_chapter) == chapter
        and chunk_start <= end
        and chunk_end >= start
    )


def get_chunk_text(result):
    """검색 결과에서 성경 본문 추출."""
    for key in ("text", "page_content", "content"):
        value = result.get(key)

        if isinstance(value, str) and value.strip():
            return value

    raise ValueError(
        f"본문 필드를 찾을 수 없습니다. "
        f"chunk_id={result.get('chunk_id')}, "
        f"keys={list(result.keys())}"
    )


def find_matches(results, book, chapter, start, end):
    return [
        (rank, result["chunk_id"])
        for rank, result in enumerate(results, start=1)
        if is_relevant(
            result["chunk_id"], book, chapter, start, end
        )
    ]


def print_results(label, results, book, chapter, start, end):
    matches = find_matches(results, book, chapter, start, end)

    print(f"\n[{label}]")

    if matches:
        for rank, chunk_id in matches[:5]:
            print(f"정답 순위: {rank} / {chunk_id}")
    else:
        print("정답 구절이 후보에 없음")

    hit_at_5 = any(rank <= 5 for rank, _ in matches)
    print(f"Hit@5: {hit_at_5}")

    print("\nTop-5:")
    for rank, result in enumerate(results[:5], start=1):
        score = result.get("rerank_score")
        score_text = (
            f" | Rerank Score: {score:.4f}"
            if score is not None else ""
        )

        print(f"{rank}. {result['chunk_id']}{score_text}")

    return matches[0][0] if matches else None


def main():
    print("검색기 및 Reranker 로딩 중...")

    dense = BibleRetriever(use_local=True)
    bm25 = BM25Retriever()
    reranker = CrossEncoder(MODEL_NAME, device="cpu")

    for question, book, chapter, start, end in QUESTIONS:
        print("\n" + "=" * 70)
        print(f"Question: {question}")

        dense_results = dense.search(
            question=question,
            translation_id="krv",
            k=100,
        )

        bm25_results = bm25.search(
            question=question,
            translation_id="krv",
            k=100,
        )

        fused = reciprocal_rank_fusion(
            result_lists=[
                dense_results[:CANDIDATE_K],
                bm25_results[:CANDIDATE_K],
            ],
            k=100,
            rrf_k=RRF_K,
        )

        # RRF 상위 50개를 재정렬 대상으로 사용
        candidates = fused[:RERANK_TOP_K]

        if not candidates:
            print("검색 후보가 없습니다.")
            continue

        before_rank = print_results(
            "RRF 적용 결과",
            candidates,
            book, chapter, start, end,
        )

        pairs = [
            (question, get_chunk_text(result))
            for result in candidates
        ]

        start_time = time.perf_counter()

        scores = reranker.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False,
        )

        elapsed = time.perf_counter() - start_time

        reranked = [
            {
                **result,
                "rerank_score": float(score),
            }
            for result, score in zip(candidates, scores)
        ]

        reranked.sort(
            key=lambda result: result["rerank_score"],
            reverse=True,
        )

        after_rank = print_results(
            "Reranker 적용 결과",
            reranked,
            book, chapter, start, end,
        )

        print("\n[비교 요약]")
        print(f"RRF 정답 순위: {before_rank}")
        print(f"Reranker 정답 순위: {after_rank}")
        print(f"Reranker 처리 시간: {elapsed:.2f}초")

        if before_rank is not None and after_rank is not None:
            difference = before_rank - after_rank

            if difference > 0:
                print(f"정답 순위 {difference}단계 상승")
            elif difference < 0:
                print(f"정답 순위 {abs(difference)}단계 하락")
            else:
                print("정답 순위 변화 없음")


if __name__ == "__main__":
    main()