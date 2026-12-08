import time

from app.rag.service import BibleRAG


QUESTIONS = [
    "여호와는 나의 목자라는 말씀은?",
    "하나님이 세상을 창조하신 과정은?",
    "믿음과 행함의 관계는?",
    "탕자의 비유는 어디에 나오는가?",
    "성경에서 스마트폰을 사용하는 방법은?",
]


def main():
    rag = BibleRAG()

    for question in QUESTIONS:
        print("\n" + "=" * 70)
        print(f"질문: {question}")

        start_time = time.perf_counter()

        try:
            result = rag.ask(
                question=question,
                translation_id="krv",
                k=5,
            )

            elapsed = time.perf_counter() - start_time

            print(f"처리 시간: {elapsed:.2f}초")

            print("\n[생성 답변]")
            print(result["answer"])

            print("\n[검증된 출처]")
            if result["sources"]:
                for source in result["sources"]:
                    print(f"- {source['chunk_id']}")
                    print(source["text"])
            else:
                print("없음")

            print("\n[검색 결과 Top-5]")
            for rank, chunk in enumerate(
                result["retrieved_chunks"], start=1
            ):
                print(f"{rank}. {chunk['chunk_id']}")

        except Exception as exc:
            print(f"\n[오류] {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()