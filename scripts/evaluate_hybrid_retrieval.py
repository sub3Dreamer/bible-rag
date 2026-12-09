import time

from dotenv import load_dotenv

load_dotenv()

from app.ingestion.loader import load_jsonl
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.evaluator import evaluate_question


CANDIDATE_K_VALUES = [10, 20, 50, 100]
RRF_K_VALUES = [1, 5, 10, 20, 40, 60, 100]
TOP_K = 5


def evaluate_parameters(
    retriever: HybridRetriever,
    questions: list[dict],
    candidate_k: int,
    rrf_k: int,
) -> dict:

    retriever.candidate_k = candidate_k
    retriever.rrf_k = rrf_k

    results = []
    search_times = []

    print("\n" + "=" * 70)
    print(f"Candidate K: {candidate_k}")
    print(f"RRF K: {rrf_k}")
    print("=" * 70)

    for item in questions:

        # 검색 시간 측정
        start_time = time.perf_counter()

        passages = retriever.search(
            question=item["question"],
            translation_id=item["translation_id"],
            k=TOP_K,
        )

        elapsed = time.perf_counter() - start_time
        search_times.append(elapsed)

        # 검색 성능 평가
        metrics = evaluate_question(
            passages=passages,
            relevant_verses=item["relevant_verses"],
        )

        results.append(metrics)

        print(
            f"{item['id']} | "
            f"Hit={metrics['hit']} | "
            f"RR={metrics['reciprocal_rank']:.3f} | "
            f"Recall={metrics['recall']:.3f} | "
            f"Time={elapsed * 1000:.2f}ms"
        )

    count = len(results)

    summary = {
        "candidate_k": candidate_k,
        "rrf_k": rrf_k,
        "hit_at_5": sum(
            r["hit"] for r in results
        ) / count,
        "mrr_at_5": sum(
            r["reciprocal_rank"] for r in results
        ) / count,
        "recall_at_5": sum(
            r["recall"] for r in results
        ) / count,
        "avg_search_ms": sum(search_times) / count * 1000,
    }

    print("\n=== Evaluation Result ===")
    print(f"Questions: {count}")
    print(f"Candidate K: {candidate_k}")
    print(f"RRF K: {rrf_k}")
    print(f"Hit@5: {summary['hit_at_5']:.3f}")
    print(f"MRR@5: {summary['mrr_at_5']:.3f}")
    print(f"Range Recall@5: {summary['recall_at_5']:.3f}")
    print(f"Avg Search Time: {summary['avg_search_ms']:.2f}ms")

    return summary


def print_comparison(summaries: list[dict]):

    print(
        f"{'Candidate K':>12} | "
        f"{'RRF K':>6} | "
        f"{'Hit@5':>7} | "
        f"{'MRR@5':>7} | "
        f"{'Recall@5':>9} | "
        f"{'Avg Time(ms)':>12}"
    )

    print("-" * 75)

    for summary in summaries:

        print(
            f"{summary['candidate_k']:>12} | "
            f"{summary['rrf_k']:>6} | "
            f"{summary['hit_at_5']:>7.3f} | "
            f"{summary['mrr_at_5']:>7.3f} | "
            f"{summary['recall_at_5']:>9.3f} | "
            f"{summary['avg_search_ms']:>12.2f}"
        )


def main():

    questions = load_jsonl(
        "data/evaluation/questions.jsonl"
    )

    if not questions:
        raise ValueError("평가 질문이 없습니다.")

    retriever = HybridRetriever(
        candidate_k=CANDIDATE_K_VALUES[0],
        rrf_k=RRF_K_VALUES[0],
    )

    # Warm-up
    print("=== Warm-up ===")

    retriever.search(
        question=questions[0]["question"],
        translation_id=questions[0]["translation_id"],
        k=TOP_K,
    )

    summaries = []

    total_start_time = time.perf_counter()

    # Candidate K + RRF K Grid Search
    for candidate_k in CANDIDATE_K_VALUES:

        for rrf_k in RRF_K_VALUES:

            summary = evaluate_parameters(
                retriever=retriever,
                questions=questions,
                candidate_k=candidate_k,
                rrf_k=rrf_k,
            )

            summaries.append(summary)

    total_elapsed = time.perf_counter() - total_start_time

    # 전체 조합 비교
    print("\n" + "=" * 75)
    print("=== Grid Search Comparison ===")
    print(f"Questions: {len(questions)}")
    print(f"Top K: {TOP_K}")
    print(f"Combinations: {len(summaries)}")
    print(f"Total Searches: {len(summaries) * len(questions)}")
    print(f"Total Evaluation Time: {total_elapsed:.2f}s")
    print("=" * 75)

    print_comparison(summaries)

    # 검색 품질 기준 정렬
    ranked_summaries = sorted(
        summaries,
        key=lambda item: (
            -item["hit_at_5"],
            -item["mrr_at_5"],
            -item["recall_at_5"],
            item["avg_search_ms"],
        ),
    )

    # 성능 상위 10개 조합 출력
    print("\n" + "=" * 75)
    print("=== Top 10 Parameter Combinations ===")
    print("=" * 75)

    print_comparison(ranked_summaries[:10])

    # 최고 성능 조합
    best = ranked_summaries[0]

    print("\n=== Best Parameter Combination ===")
    print(f"Candidate K: {best['candidate_k']}")
    print(f"RRF K: {best['rrf_k']}")
    print(f"Hit@5: {best['hit_at_5']:.3f}")
    print(f"MRR@5: {best['mrr_at_5']:.3f}")
    print(f"Range Recall@5: {best['recall_at_5']:.3f}")
    print(f"Avg Search Time: {best['avg_search_ms']:.2f}ms")


if __name__ == "__main__":
    main()