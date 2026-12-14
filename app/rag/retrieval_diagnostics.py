"""검색 결과의 순위와 근거 확보율만 평가한다."""
from app.rag.evaluator import evaluate_question, is_relevant, normalize_relevant_groups
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.hybrid_retriever import DEFAULT_RRF_K, DEFAULT_TOP_K


def measure(passages, gold):
    groups = normalize_relevant_groups(**gold)
    ranges = [r for group in groups for r in group]
    first = next((i for i, p in enumerate(passages, 1) if is_relevant(p, ranges)), None)
    return {
        "first_rank": first,
        "returned": len(passages),
        **evaluate_question(passages, **gold),
    }


def diagnose(dense, bm25, gold, depth):
    """두 prefix를 동일 순서로 RRF에 전달하고 전체 합집합과 Top5를 비교한다."""
    if depth < DEFAULT_TOP_K:
        raise ValueError("depth must cover top_k")
    lists = [dense[:depth], bm25[:depth]]
    fused = reciprocal_rank_fusion(lists, k=sum(map(len, lists)), rrf_k=DEFAULT_RRF_K)
    individual = [measure(items, gold) for items in lists]
    union = measure(fused, gold)
    top = measure(fused[:DEFAULT_TOP_K], gold)
    best = min((m["first_rank"] for m in individual if m["hit"]), default=None)
    if best is None:
        status = "candidate_miss"
    elif best <= DEFAULT_TOP_K:
        status = "maintained" if top["hit"] else "fusion_loss"
    else:
        status = "fusion_gain" if top["hit"] else "candidate_hit_top5_miss"

    return {
        "dense": individual[0],
        "bm25": individual[1],
        "hybrid": measure(fused[:depth], gold),
        "hybrid_top5": top,
        "fused_union": union,
        "status": status,
        "rank_change": union["first_rank"] - best if best is not None else None,
        "full_coverage_lost": bool(union["full_coverage"] and not top["full_coverage"]),
        "top5_ids": [p["chunk_id"] for p in fused[:DEFAULT_TOP_K]],
    }
