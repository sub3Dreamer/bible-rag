import json
import re
import time

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from app.rag.retriever import BibleRetriever
from app.rag.bm25_retriever import BM25Retriever
from app.rag.fusion import reciprocal_rank_fusion

from app.utils.bible_verse import get_verses_by_chunk_id


QUESTIONS = [
    ("여호와는 나의 목자라는 말씀은?", "PSA", 23, 1, 1),
    ("탕자의 비유는 어디에 나오는가?", "LUK", 15, 11, 32),
    ("삼위일체와 관련된 성경 말씀은?", "MAT", 28, 19, 19),
]

CANDIDATE_K = 50
TOP_K = 5

SYSTEM_PROMPT = """
당신은 한국어 성경 본문 검색을 위한 검색문 생성기입니다.

목표:
사용자의 질문에 포함된 개념, 비유, 사건명, 신학 용어를
성경 본문에서 검색할 수 있는 구체적인 설명문으로 바꿉니다.

중요:
당신의 임무는 성경 구절의 위치를 답하는 것이 아닙니다.
책 이름, 장 번호, 절 번호를 답하지 마세요.

규칙:
1. 성경의 인물, 행동, 사건, 대화, 표현을 중심으로 설명하세요.
2. 원래 질문의 의미를 유지하세요.
3. 질문을 단순히 바꿔 쓰지 마세요.
4. 특정 장절이나 성경 책 이름을 출력하지 마세요.
5. 확신할 수 없는 내용을 지어내지 마세요.
6. 검색문은 한 문장으로 작성하세요.
7. 반드시 JSON 객체 하나만 출력하세요.

출력 형식:
{"search_query": "검색에 사용할 구체적인 설명문"}

좋은 출력 예시:
입력: 여호와는 나의 목자라는 말씀은?
출력: {"search_query": "하나님께서 나의 목자가 되시며 부족함이 없다는 말씀"}

나쁜 출력 예시:
{"search_query": "출애굽기 33:16"}
"""


def validate_query(original, expanded):
    if not isinstance(expanded, str):
        return original, False

    expanded = expanded.strip()

    # 비어 있거나 너무 짧은 검색문 거부
    if len(expanded) < 15:
        return original, False

    # 장절 형태 출력 거부
    patterns = [
        r"\d+\s*장\s*\d+",
        r"\d+\s*:\s*\d+",
        r"\d+\s*절",
    ]

    if any(re.search(pattern, expanded) for pattern in patterns):
        return original, False

    # 질문을 그대로 반환한 경우 거부
    if expanded == original:
        return original, False

    return expanded, True


def expand_query(llm, question):
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=question),
    ]

    try:
        response = llm.invoke(messages)
        data = json.loads(response.content)
        expanded = data.get("search_query", "")
        return validate_query(question, expanded)

    except (json.JSONDecodeError, AttributeError, TypeError):
        return question, False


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
        rrf_k=60,
    )


def is_relevant(chunk_id, book, chapter, start, end):
    _, chunk_book, chunk_chapter, verse_range = chunk_id.split(":")
    chunk_start, chunk_end = map(int, verse_range.split("-"))

    return (
        chunk_book == book
        and int(chunk_chapter) == chapter
        and chunk_start <= end
        and chunk_end >= start
    )


def print_results(label, results, book, chapter, start, end):
    matches = [
        (rank, result["chunk_id"])
        for rank, result in enumerate(results, start=1)
        if is_relevant(
            result["chunk_id"], book, chapter, start, end
        )
    ]

    print(f"\n[{label}]")

    if matches:
        rank, chunk_id = matches[0]

        print(f"정답 순위: {rank}")
        print(f"정답 청크: {chunk_id}")
        print(f"Hit@5: {rank <= TOP_K}")

        # 정답 청크의 실제 성경 본문만 출력
        print("\n[정답 구절]")
        print(get_verses_by_chunk_id(chunk_id))

    else:
        print("정답 청크 미검색")
        print("Hit@5: False")

    print("\nTop-5:")
    for rank, result in enumerate(results[:TOP_K], start=1):
        print(f"{rank}. {result['chunk_id']}")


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

        original_results = search_hybrid(dense, bm25, question)

        start_time = time.perf_counter()
        expanded_query, is_valid = expand_query(llm, question)
        elapsed = time.perf_counter() - start_time

        print(f"확장 질문: {expanded_query}")
        print(f"확장 유효성: {is_valid}")
        print(f"생성 시간: {elapsed:.2f}초")

        print_results(
            "원본 질문 검색",
            original_results,
            book, chapter, start, end,
        )

        if not is_valid:
            print("\n[확장 질문 검색]")
            print("유효성 검증 실패로 검색 생략")
            continue

        expanded_results = search_hybrid(
            dense, bm25, expanded_query
        )

        print_results(
            "자동 확장 질문 검색",
            expanded_results,
            book, chapter, start, end,
        )


if __name__ == "__main__":
    main()