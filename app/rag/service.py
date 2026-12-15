from app.rag.context_expansion import format_context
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
        generator: BibleGenerator | None = None,
    ):
        self.retriever = HybridRetriever(
            dense_backend=dense_backend,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
        )
        self.generator = generator if generator is not None else BibleGenerator()

    def ask(
        self,
        question: str,
        translation_id: str = "krv",
        k: int = DEFAULT_TOP_K,
    ) -> dict:
        self.validate_request(question, k)

        # 2. Hybrid Search
        chunks = self.retriever.search(
            question=question,
            translation_id=translation_id,
            k=k,
        )

        return self.answer_from_chunks(question, chunks)

    @staticmethod
    def validate_request(question: str, k: int) -> None:
        if not question.strip():
            raise ValueError("질문이 비어 있습니다.")
        if k < 1:
            raise ValueError("k는 1 이상이어야 합니다.")

    def answer_from_chunks(self, question: str, chunks: list[dict]) -> dict:
        """이미 검색한 청크를 사용해 답변을 생성하고 근거를 검증한다."""
        # 3. 검색 결과가 없는 경우
        if not chunks:
            return {
                "question": question,
                "answer": "관련 성경 구절을 찾지 못했습니다.",
                "sources": [],
                "retrieved_chunks": [],
            }

        generation = self.generate_answer(question, chunks)
        return self.verified_response(question, chunks, generation)

    def generate_answer(self, question: str, chunks: list[dict]) -> dict:
        return self.generator.generate(
            question=question,
            context=format_context(chunks),
        )

    def verified_response(self, question: str, chunks: list[dict], generation: dict) -> dict:
        answer = generation["answer"]
        source_ids = generation["source_ids"]

        valid_source_ids = self.validate_evidence(
            generation,
            chunks,
        )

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
            return self.abstain(question, chunks)

        # 7. 구조화된 결과 반환
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": chunks,
        }

    @staticmethod
    def abstain(question: str, chunks: list[dict]) -> dict:
        return dict(question=question, answer="제공된 자료에서 답을 확인할 수 없습니다.",
                    sources=[], retrieved_chunks=chunks)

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
