from app.rag.bm25_retriever import BM25Retriever
from app.rag.fusion import reciprocal_rank_fusion


DEFAULT_DENSE_BACKEND = "exact"
DEFAULT_CANDIDATE_K = 50
DEFAULT_RRF_K = 10
DEFAULT_TOP_K = 5


class HybridRetriever:
    def __init__(
        self,
        dense_retriever=None,
        bm25_retriever=None,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        rrf_k: int = DEFAULT_RRF_K,
        *,
        dense_backend: str = DEFAULT_DENSE_BACKEND,
    ):
        if candidate_k <= 0:
            raise ValueError("candidate_k must be > 0")

        if dense_backend not in ("exact", "ann"):
            raise ValueError("dense_backend must be 'exact' or 'ann'")

        if dense_retriever is None:
            if dense_backend == "exact":
                from app.rag.exact_retriever import ExactDenseRetriever

                dense_retriever = ExactDenseRetriever()
            else:
                from app.rag.retriever import BibleRetriever

                dense_retriever = BibleRetriever(use_local=True)

        self.dense_retriever = dense_retriever

        self.bm25_retriever = (
            bm25_retriever
            if bm25_retriever is not None
            else BM25Retriever()
        )

        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    def search(
        self,
        question: str,
        translation_id: str = "krv",
        k: int = DEFAULT_TOP_K,
    ) -> list[dict]:
        if k <= 0:
            return []

        candidate_k = max(self.candidate_k, k)

        dense_results = self.dense_retriever.search(
            question=question,
            translation_id=translation_id,
            k=candidate_k,
        )

        bm25_results = self.bm25_retriever.search(
            question=question,
            translation_id=translation_id,
            k=candidate_k,
        )

        return reciprocal_rank_fusion(
            result_lists=[dense_results, bm25_results],
            k=k,
            rrf_k=self.rrf_k,
        )
