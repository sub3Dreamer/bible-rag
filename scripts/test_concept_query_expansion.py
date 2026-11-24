import time

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from app.rag.retriever import BibleRetriever
from app.rag.bm25_retriever import BM25Retriever
from app.rag.fusion import reciprocal_rank_fusion


QUESTIONS = [
    (
        "여호와는 나의 목자라는 말씀은?",
        "여호와께서 나의 목자가 되시며 부족함이 없다는 말씀",
        "PSA", 23, 1, 1,
    ),
    (
        "탕자의 비유는 어디에 나오는가?",
        "아들이 아버지의 재산을 받아 먼 나라로 떠났다가 돌아오는 이야기",
        "LUK", 15, 11, 32,
    ),
    (
        "삼위일체와 관련된 성경 말씀은?",
        "아버지와 아들과 성령의 이름으로 세례를 주라는 말씀",
        "MAT", 28, 19, 19,
    ),
]

CANDIDATE_K = 50
RRF_K = 60
TOP_K = 5


def is_relevant(chunk_id, book, chapter, start, end):
    if book is None:
        return False

    _, chunk_book, chunk_chapter, verse_range = chunk_id.split(":")
    chunk_start, chunk_end = map(int, verse_range.split("-"))

    return (
        chunk_book == book
        and int(chunk_chapter) == chapter
        and chunk_start <= end
        and chunk_end >= start
    )


def expand_query(llm, question):
    system_prompt = """
당신은 한국어 성경 검색을 돕는 질의 확장 도우미입니다.

사용자 질문을 성경 본문에 등장할 법한
구체적인 사건, 인물, 행동 또는 표현으로 풀어 쓰세요.

규칙:
1. 질문의 의미를 유지하세요.
2. 단순히 조사나 어순만 변경하지 마세요.
3. 성경 본문에 없는 신학 용어는 관련된 구체적인 표현으로 설명하세요.
4. 확실하지 않은 성경 구절이나 장절 번호를 만들어내지 마세요.
5. 설명을 위한 새로운 사건이나 인물을 지어내지 마세요.
6. 검색용 문장 하나만 출력하세요.
7. 답변이나 해설은 작성하지 마세요.

예시:
질문: 탕자의 비유는 어디에 나오는가?
검색문: 아들이 아버지의 재산을 받아 먼 나라로 떠났다가 돌아오는 이야기
"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=question),
    ]

    response = llm.invoke(messages)
    return response.content.strip()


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


def find_matches(results, book, chapter, start, end):
    if book is None:
        return []

    return [
        (rank, result["chunk_id"])
        for rank, result in enumerate(results, start=1)
        if is_relevant(
            result["chunk_id"], book, chapter, start, end
        )
    ]


def print_result(label, results, book, chapter, start, end):
    print(f"\n[{label}]")

    matches = find_matches(results, book, chapter, start, end)

    if book is not None:
        if matches:
            print(f"정답 순위: {matches[0][0]}")
            print(f"정답 청크: {matches[0][1]}")
        else:
            print("정답 청크 미검색")

        print(f"Hit@5: {any(rank <= 5 for rank, _ in matches)}")
    else:
        print("정답 범위 미지정: 정량 평가 제외")

    print("Top-5:")
    for rank, result in enumerate(results[:TOP_K], start=1):
        print(f"{rank}. {result['chunk_id']}")


def main():
    print("모델 및 검색기 로딩 중...")

    dense = BibleRetriever(use_local=True)
    bm25 = BM25Retriever()

    # llm = ChatOllama(
    #     model="qwen2.5:3b",
    #     temperature=0,
    # )

    for question, expanded_query, book, chapter, start, end in QUESTIONS:
        print("\n" + "=" * 70)
        print(f"원본 질문: {question}")
        print(f"수동 확장 질문: {expanded_query}")

        original_results = search_hybrid(dense, bm25, question)
        expanded_results = search_hybrid(dense, bm25, expanded_query)

        print_result(
            "원본 질문 검색",
            original_results,
            book, chapter, start, end,
        )

        print_result(
            "수동 확장 질문 검색",
            expanded_results,
            book, chapter, start, end,
        )


if __name__ == "__main__":
    main()