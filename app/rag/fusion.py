from collections import defaultdict
from math import isfinite


def reciprocal_rank_fusion(
    result_lists: list[list[dict]],
    k: int = 5,
    rrf_k: int = 60,
    *,
    weights: tuple[float, ...] | None = None,
) -> list[dict]:
    """여러 검색 결과를 RRF 방식으로 결합한다."""

    if k <= 0:
        return []

    if rrf_k < 0:
        raise ValueError("rrf_k must be >= 0")

    scores = defaultdict(float)
    documents = {}

    if weights is None:
        weights = (1.0,) * len(result_lists)
    if len(weights) != len(result_lists) or any(not isfinite(w) or w <= 0 for w in weights):
        raise ValueError("Expected one positive finite weight per result list")
    for results, weight in zip(result_lists, weights, strict=True):
        seen = set()

        for rank, document in enumerate(results, start=1):
            chunk_id = document["chunk_id"]

            # 같은 검색기에서 중복된 청크는 한 번만 반영
            if chunk_id in seen:
                continue

            seen.add(chunk_id)

            scores[chunk_id] += weight / (rrf_k + rank)

            if chunk_id not in documents:
                documents[chunk_id] = document

    ranked_ids = sorted(
        scores,
        key=lambda chunk_id: scores[chunk_id],
        reverse=True,
    )

    fused_results = []

    for chunk_id in ranked_ids[:k]:
        result = documents[chunk_id].copy()
        result["rrf_score"] = scores[chunk_id]
        fused_results.append(result)

    return fused_results
