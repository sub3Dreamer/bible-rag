from app.rag.hybrid_retriever import (
    HybridRetriever,
    DEFAULT_DENSE_BACKEND,
    DEFAULT_CANDIDATE_K,
    DEFAULT_RRF_K,
    DEFAULT_TOP_K,
)
from app.rag.generator import BibleGenerator


class BibleRAG:
    def __init__(
        self,
        *,
        dense_backend: str = DEFAULT_DENSE_BACKEND,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        rrf_k: int = DEFAULT_RRF_K,
    ):
        self.retriever = HybridRetriever(
            dense_backend=dense_backend,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
        )
        self.generator = BibleGenerator()

    def ask(
        self,
        question: str,
        translation_id: str = "krv",
        k: int = DEFAULT_TOP_K,
    ) -> dict:
        # 1. 사용자 질문 검증
        if not question.strip():
            raise ValueError("질문이 비어 있습니다.")

        if k < 1:
            raise ValueError("k는 1 이상이어야 합니다.")

        # 2. Hybrid Search
        chunks = self.retriever.search(
            question=question,
            translation_id=translation_id,
            k=k,
        )

        # print("\n=== DEBUG: Retrieved Chunks ===")
        # for index, chunk in enumerate(chunks, start=1):
        #     print(f"{index}. {chunk['chunk_id']}")

        # 3. 검색 결과가 없는 경우
        if not chunks:
            return {
                "question": question,
                "answer": "관련 성경 구절을 찾지 못했습니다.",
                "sources": [],
                "retrieved_chunks": [],
            }

        # 4. LLM에 전달할 컨텍스트 구성
        context_parts = []

        for index, chunk in enumerate(chunks, start=1):
            context_parts.append(
                f"[자료 {index}]\n"
                f"출처: {chunk['chunk_id']}\n"
                f"내용: {chunk['text']}"
            )

        context = "\n\n".join(context_parts)

        # 5. 로컬 LLM 답변 생성
        generation = self.generator.generate(
            question=question,
            context=context,
        )

        print("\n=== DEBUG: Generation ===")
        print(generation)

        answer = generation["answer"]
        source_ids = generation["source_ids"]

        # print("\n=== DEBUG: Source IDs ===")
        # print(source_ids)
        # print("Source IDs Type:", type(source_ids))

        valid_source_ids = self.validate_evidence(
            generation,
            chunks,
        )

        print("\n=== DEBUG: Evidence Validation ===")
        print(f"LLM 선택 출처: {source_ids}")
        print(f"검증 통과 출처: {sorted(valid_source_ids)}")

        # 6. 검색 결과 기반 출처 구성
        sources = []
        seen = set()

        for source_id in source_ids:
            if source_id not in valid_source_ids:
                continue

            if type(source_id) is not int:
                continue

            if source_id < 1 or source_id > len(chunks):
                continue

            if source_id in seen:
                continue

            seen.add(source_id)

            chunk = chunks[source_id - 1]

            sources.append({
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
            })

        if not sources or set(source_ids) != valid_source_ids:
            answer = "제공된 자료에서 답을 확인할 수 없습니다."
            sources = []

        # 7. 구조화된 결과 반환
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": chunks,
        }

    @staticmethod
    def normalize_text(text: str) -> str:
        """공백 및 줄바꿈 차이를 제거한다."""
        return "".join(text.split())


    def validate_evidence(self, generation, chunks):
        source_ids = set(generation["source_ids"])
        evidence = generation["evidence"]

        valid_source_ids = set()
        invalid_source_ids = set()

        for item in evidence:
            source_id = item["source_id"]
            quote = item["quote"]

            if source_id not in source_ids:
                invalid_source_ids.add(source_id)
                continue

            if not 1 <= source_id <= len(chunks):
                invalid_source_ids.add(source_id)
                continue

            chunk = chunks[source_id - 1]

            normalized_quote = self.normalize_text(quote)
            normalized_text = self.normalize_text(chunk["text"])

            if normalized_quote and normalized_quote in normalized_text:
                valid_source_ids.add(source_id)
            else:
                invalid_source_ids.add(source_id)

        if invalid_source_ids:
            return set()

        return valid_source_ids