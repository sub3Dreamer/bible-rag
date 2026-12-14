"""Optional cross-encoder reranking of the existing Hybrid retrieval results."""
from math import isfinite


class RerankedRetriever:
    def __init__(self, hybrid, model, depth, *, batch_size=8):
        if depth < 1 or batch_size < 1:
            raise ValueError("depth and batch_size must be positive")
        self.hybrid = hybrid
        self.model = model
        self.depth = depth
        self.batch_size = batch_size

    def search(self, question, translation_id="krv", k=5):
        if k <= 0:
            return []
        candidates = self.hybrid.search(
            question, translation_id=translation_id, k=max(k, self.depth)
        )
        if not candidates:
            return []
        scores = self.model.predict(
            [(question, row["text"]) for row in candidates],
            batch_size=self.batch_size, show_progress_bar=False,
        )
        ranked = []
        for row, score in zip(candidates, scores, strict=True):
            value = float(score)
            if not isfinite(value):
                raise ValueError("Non-finite rerank score")
            ranked.append(dict(row, rerank_score=value))
        ranked.sort(key=lambda row: row["rerank_score"], reverse=True)
        return ranked[:k]
