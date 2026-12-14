import argparse
import hashlib
import json
import math
import time

from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

load_dotenv()

from app.ingestion.loader import load_jsonl
from app.rag.hybrid_retriever import (
    HybridRetriever,
    DEFAULT_DENSE_BACKEND,
    DEFAULT_CANDIDATE_K,
    DEFAULT_RRF_K,
    DEFAULT_TOP_K,
)
from app.rag.evaluator import evaluate_question, normalize_relevant_groups


ROOT_DIR = Path(__file__).resolve().parents[1]

QUESTIONS_PATH = (
    ROOT_DIR / "data" / "evaluation" / "questions.jsonl"
)

RESULTS_DIR = (
    ROOT_DIR / "data" / "evaluation" / "results"
)

CANDIDATE_K_VALUES = [10, 20, 50, 100]
RRF_K_VALUES = [1, 5, 10, 20, 40, 60, 100]



# ==================================================
# CLI 실행 옵션
# ==================================================


def parse_args():

    parser = argparse.ArgumentParser(
        description="Bible RAG Hybrid Retrieval Evaluation"
    )

    parser.add_argument(
        "--split",
        choices=["dev", "test"],
        default="dev",
        help="평가 데이터셋 선택",
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=DEFAULT_CANDIDATE_K,
    )

    parser.add_argument(
        "--rrf-k",
        type=int,
        default=DEFAULT_RRF_K,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
    )

    parser.add_argument(
        "--grid-search",
        action="store_true",
        help="Candidate K 및 RRF K Grid Search 실행",
    )

    parser.add_argument("--dataset", type=Path, default=QUESTIONS_PATH)

    parser.add_argument(
        "--dense-backend",
        choices=["ann", "exact"],
        default=DEFAULT_DENSE_BACKEND,
        help="Dense 검색 방식 선택",
    )

    args = parser.parse_args()
    args.dataset = (ROOT_DIR / args.dataset).resolve()
    if not args.dataset.is_file():
        parser.error(f"데이터셋 파일이 없습니다: {args.dataset}")

    if args.candidate_k < 1:
        parser.error("Candidate K는 1 이상이어야 합니다.")

    if args.rrf_k < 1:
        parser.error("RRF K는 1 이상이어야 합니다.")

    if args.top_k < 1:
        parser.error("Top K는 1 이상이어야 합니다.")

    if args.grid_search and args.split == "test":
        parser.error(
            "Grid Search는 Dev Set에서만 실행할 수 있습니다."
        )

    if args.grid_search:
        if args.top_k > min(CANDIDATE_K_VALUES):
            parser.error(
                "Grid Search의 Top K는 최소 Candidate K "
                "이하여야 합니다."
            )

    elif args.candidate_k < args.top_k:
        parser.error(
            "Candidate K는 Top K 이상이어야 합니다."
        )

    return args


# ==================================================
# 평가 데이터셋 로드
# ==================================================


def load_evaluation_questions(
    split: str,
    dataset_path: Path = QUESTIONS_PATH,
) -> tuple[list[dict], int]:

    questions = load_jsonl(str(dataset_path))

    selected_questions = [
        item
        for item in questions
        if item["split"] == split
    ]

    answerable_questions = [
        item
        for item in selected_questions
        if item["answerable"] is True
    ]

    excluded_count = (
        len(selected_questions)
        - len(answerable_questions)
    )

    if not answerable_questions:
        raise ValueError(
            f"평가 가능한 질문이 없습니다: {split}"
        )

    return answerable_questions, excluded_count


# ==================================================
# 백분위수 계산
# ==================================================


def calculate_percentile(
    values: list[float],
    percentile: float,
) -> float:

    if not values:
        return 0.0

    sorted_values = sorted(values)

    position = (
        (len(sorted_values) - 1)
        * percentile
        / 100
    )

    lower_index = math.floor(position)
    upper_index = math.ceil(position)

    if lower_index == upper_index:
        return sorted_values[lower_index]

    weight = position - lower_index

    return (
        sorted_values[lower_index] * (1 - weight)
        + sorted_values[upper_index] * weight
    )


# ==================================================
# 평가 결과 집계
# ==================================================


def summarize_results(
    results: list[dict],
) -> dict:

    if not results:
        raise ValueError("집계할 평가 결과가 없습니다.")

    search_times = [
        item["search_time_ms"]
        for item in results
    ]

    return {
        "count": len(results),

        "hit": mean(
            item["hit"]
            for item in results
        ),

        "mrr": mean(
            item["reciprocal_rank"]
            for item in results
        ),

        "range_recall": mean(
            item["recall"]
            for item in results
        ),

        "verse_recall": mean(
            item["verse_recall"]
            for item in results
        ),

        "full_coverage": mean(item["full_coverage"] for item in results),

        "avg_search_ms": mean(search_times),

        "p50_search_ms": calculate_percentile(
            search_times, 50
        ),

        "p95_search_ms": calculate_percentile(
            search_times, 95
        ),
    }


# ==================================================
# 카테고리별 평가 결과 집계
# ==================================================


def summarize_categories(
    results: list[dict],
) -> dict:

    grouped_results = defaultdict(list)

    for item in results:

        category = item["category"]

        grouped_results[category].append(item)

    return {
        category: summarize_results(items)
        for category, items
        in sorted(grouped_results.items())
    }


# ==================================================
# 단일 파라미터 조합 평가
# ==================================================


def evaluate_parameters(
    retriever: HybridRetriever,
    questions: list[dict],
    candidate_k: int,
    rrf_k: int,
    top_k: int,
) -> dict:

    retriever.candidate_k = candidate_k
    retriever.rrf_k = rrf_k

    results = []

    print("\n" + "=" * 90)
    print(f"Candidate K: {candidate_k}")
    print(f"RRF K: {rrf_k}")
    print(f"Top K: {top_k}")
    print("=" * 90)

    for item in questions:

        start_time = time.perf_counter()

        passages = retriever.search(
            question=item["question"],
            translation_id=item["translation_id"],
            k=top_k,
        )

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

        gold_keys = [key for key in ("relevant_verses", "relevant_groups") if key in item]
        if len(gold_keys) != 1:
            raise ValueError(f"{item['id']}: 정답 필드는 하나만 필요합니다.")
        gold = {key: item[key] for key in gold_keys}
        groups = normalize_relevant_groups(**gold)
        if not groups:
            raise ValueError(f"{item['id']}: 정답 그룹이 없습니다.")
        metrics = evaluate_question(passages=passages, **gold)

        result = {
            "id": item["id"],
            "question": item["question"],
            "translation_id": item["translation_id"],
            "category": item["category"],
            "split": item["split"],

            "hit": metrics["hit"],
            "reciprocal_rank": metrics["reciprocal_rank"],
            "recall": metrics["recall"],
            "verse_recall": metrics["verse_recall"],
            "full_coverage": metrics["full_coverage"],

            "search_time_ms": elapsed_ms,

            **gold,
            "normalized_relevant_groups": groups,
            "dataset_schema": "v3" if "relevant_groups" in gold else "v2",

            "retrieved_chunk_ids": [
                passage["chunk_id"]
                for passage in passages
            ],
        }

        results.append(result)

        print(
            f"{item['id']} | "
            f"{item['category']:16} | "
            f"Hit={metrics['hit']} | "
            f"RR={metrics['reciprocal_rank']:.3f} | "
            f"Range={metrics['recall']:.3f} | "
            f"Verse={metrics['verse_recall']:.3f} | "
            f"Full={metrics['full_coverage']} | "
            f"Time={elapsed_ms:.2f}ms"
        )

    summary = summarize_results(results)

    category_summaries = summarize_categories(
        results
    )

    failed_questions = [
        item
        for item in results
        if item["hit"] == 0
    ]

    partial_coverage_questions = [
        item
        for item in results
        if item["hit"] == 1
        and item["full_coverage"] == 0
    ]

    return {
        "candidate_k": candidate_k,
        "rrf_k": rrf_k,
        "top_k": top_k,

        "summary": summary,

        "categories": category_summaries,

        "failed_questions": failed_questions,

        "partial_coverage_questions":
            partial_coverage_questions,

        "results": results,
    }


# ==================================================
# 전체 평가 결과 출력
# ==================================================


def print_summary(
    evaluation: dict,
):

    summary = evaluation["summary"]
    top_k = evaluation["top_k"]

    print("\n=== Evaluation Result ===")
    print(f"Dense Backend: {evaluation['dense_backend']}")

    print(f"Questions: {summary['count']}")
    print(f"Candidate K: {evaluation['candidate_k']}")
    print(f"RRF K: {evaluation['rrf_k']}")
    print(f"Top K: {top_k}")

    print(f"Hit@{top_k}: {summary['hit']:.3f}")
    print(f"MRR@{top_k}: {summary['mrr']:.3f}")

    print(
        f"Range Recall@{top_k}: "
        f"{summary['range_recall']:.3f}"
    )

    print(
        f"Verse Recall@{top_k}: "
        f"{summary['verse_recall']:.3f}"
    )

    print(f"Full Coverage@{top_k}: {summary['full_coverage']:.3f}")

    print(
        f"Avg Search Time: "
        f"{summary['avg_search_ms']:.2f}ms"
    )

    print(
        f"P50 Search Time: "
        f"{summary['p50_search_ms']:.2f}ms"
    )

    print(
        f"P95 Search Time: "
        f"{summary['p95_search_ms']:.2f}ms"
    )


# ==================================================
# 카테고리별 평가 결과 출력
# ==================================================


def print_category_comparison(
    evaluation: dict,
):

    top_k = evaluation["top_k"]

    print("\n=== Category Evaluation ===")

    print(
        f"{'Category':20} | "
        f"{'Count':>5} | "
        f"{f'Hit@{top_k}':>7} | "
        f"{f'MRR@{top_k}':>7} | "
        f"{'Range Recall':>12} | "
        f"{'Verse Recall':>12} | "
        f"{'Full Coverage':>13} | "
        f"{'Avg(ms)':>8}"
    )

    print("-" * 110)

    for category, summary in (
        evaluation["categories"].items()
    ):

        print(
            f"{category:20} | "
            f"{summary['count']:>5} | "
            f"{summary['hit']:>7.3f} | "
            f"{summary['mrr']:>7.3f} | "
            f"{summary['range_recall']:>12.3f} | "
            f"{summary['verse_recall']:>12.3f} | "
            f"{summary['full_coverage']:>13.3f} | "
            f"{summary['avg_search_ms']:>8.2f}"
        )


# ==================================================
# 정답 구절 범위 출력
# ==================================================


def print_relevant_verses(
    item: dict,
):

    translation_id = item["translation_id"]

    for index, group in enumerate(item["normalized_relevant_groups"], start=1):
        print(f"  Group {index} (AND; alternatives are OR)")
        for relevant in group:
            print(
                f"    - {translation_id}:"
                f"{relevant['book_id']}:"
                f"{relevant['chapter']}:"
                f"{relevant['start_verse']}-"
                f"{relevant['end_verse']}"
            )


# ==================================================
# 검색 실패 질문 출력
# ==================================================


def print_failed_questions(
    evaluation: dict,
):

    failed_questions = evaluation["failed_questions"]

    print("\n=== Failed Questions ===")
    print(f"Count: {len(failed_questions)}")

    if not failed_questions:
        print("검색 실패 질문이 없습니다.")
        return

    for item in failed_questions:

        print("\n" + "-" * 70)

        print(f"ID: {item['id']}")
        print(f"Category: {item['category']}")
        print(f"Question: {item['question']}")

        print("\n[Expected Verses]")

        print_relevant_verses(item)

        print("\n[Retrieved Chunks]")

        for rank, chunk_id in enumerate(
            item["retrieved_chunk_ids"],
            start=1,
        ):
            print(f"  {rank}. {chunk_id}")


# ==================================================
# 정답 구절 일부만 검색된 질문 출력
# ==================================================


def print_partial_coverage_questions(
    evaluation: dict,
):

    questions = evaluation[
        "partial_coverage_questions"
    ]

    print("\n=== Partial Coverage Questions ===")
    print(f"Count: {len(questions)}")

    if not questions:
        print("부분 검색 질문이 없습니다.")
        return

    sorted_questions = sorted(
        questions,
        key=lambda item: item["verse_recall"],
    )

    for item in sorted_questions:

        print(
            f"{item['id']} | "
            f"{item['category']:16} | "
            f"Range={item['recall']:.3f} | "
            f"Verse={item['verse_recall']:.3f} | "
            f"Full={item['full_coverage']} | "
            f"{item['question']}"
        )
        print_relevant_verses(item)
        for rank, chunk_id in enumerate(item["retrieved_chunk_ids"], start=1):
            print(f"  {rank}. {chunk_id}")


# ==================================================
# Grid Search 결과 비교
# ==================================================


def print_comparison(
    evaluations: list[dict],
):

    top_k = evaluations[0]["top_k"]

    print(
        f"{'Candidate K':>12} | "
        f"{'RRF K':>6} | "
        f"{f'Hit@{top_k}':>7} | "
        f"{f'MRR@{top_k}':>7} | "
        f"{'Range Recall':>12} | "
        f"{'Verse Recall':>12} | "
        f"{'Full Coverage':>13} | "
        f"{'Avg(ms)':>8} | "
        f"{'P95(ms)':>8}"
    )

    print("-" * 115)

    for evaluation in evaluations:

        summary = evaluation["summary"]

        print(
            f"{evaluation['candidate_k']:>12} | "
            f"{evaluation['rrf_k']:>6} | "
            f"{summary['hit']:>7.3f} | "
            f"{summary['mrr']:>7.3f} | "
            f"{summary['range_recall']:>12.3f} | "
            f"{summary['verse_recall']:>12.3f} | "
            f"{summary['full_coverage']:>13.3f} | "
            f"{summary['avg_search_ms']:>8.2f} | "
            f"{summary['p95_search_ms']:>8.2f}"
        )


# ==================================================
# Grid Search 순위 결정
# ==================================================


def rank_evaluations(
    evaluations: list[dict],
) -> list[dict]:

    return sorted(
        evaluations,
        key=lambda item: (
            -item["summary"]["hit"],
            -item["summary"]["mrr"],
            -item["summary"]["range_recall"],
            -item["summary"]["verse_recall"],
            -item["summary"]["full_coverage"],
            item["summary"]["avg_search_ms"],
        ),
    )


# ==================================================
# 평가 결과 JSON 저장
# ==================================================


def save_evaluation_results(
    args,
    evaluations: list[dict],
    best_evaluation: dict,
    excluded_count: int,
    total_elapsed: float,
    dataset_hash: str,
):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    mode = (
        "grid_search"
        if args.grid_search
        else "single"
    )

    filename = (
        f"hybrid_{args.dense_backend}_{args.dataset.stem}_{args.split}_{mode}_{timestamp}.json"
    )

    output_path = RESULTS_DIR / filename

    payload = {
        "timestamp": datetime.now().astimezone().isoformat(),

        "retriever": "hybrid",
        "dense_backend": args.dense_backend,

        "mode": mode,
        "split": args.split,
        "top_k": args.top_k,

        "dataset": str(
            args.dataset.relative_to(ROOT_DIR)
            if args.dataset.is_relative_to(ROOT_DIR)
            else args.dataset
        ),

        "dataset_sha256": dataset_hash,
        "evaluation_schema_version": 3,
        "dataset_schemas": sorted({item["dataset_schema"] for item in best_evaluation["results"]}),

        "evaluated_questions":
            best_evaluation["summary"]["count"],

        "excluded_unanswerable_questions":
            excluded_count,

        "combinations": len(evaluations),

        "total_searches": sum(
            item["summary"]["count"]
            for item in evaluations
        ),

        "total_evaluation_seconds": total_elapsed,

        "best_evaluation": {
            "dense_backend": args.dense_backend,
            "candidate_k":
                best_evaluation["candidate_k"],

            "rrf_k":
                best_evaluation["rrf_k"],

            "summary":
                best_evaluation["summary"],
        },

        "evaluations": evaluations,
    }

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\n=== Evaluation Results Saved ===")
    print(output_path)


# ==================================================
# Main
# ==================================================


def main():

    args = parse_args()

    dataset_hash = hashlib.sha256(
        args.dataset.read_bytes()
    ).hexdigest()

    questions, excluded_count = (
        load_evaluation_questions(args.split, args.dataset)
    )

    if args.grid_search:

        parameter_combinations = [
            (candidate_k, rrf_k)

            for candidate_k in CANDIDATE_K_VALUES
            for rrf_k in RRF_K_VALUES
        ]

    else:

        parameter_combinations = [
            (args.candidate_k, args.rrf_k)
        ]

    print("=== Hybrid Retrieval Evaluation ===")
    print(f"Dataset: {args.dataset}")

    print(f"Split: {args.split}")
    print(f"Dense Backend: {args.dense_backend}")

    print(
        f"Mode: "
        f"{'Grid Search' if args.grid_search else 'Single'}"
    )

    print(f"Questions: {len(questions)}")
    print(f"Excluded Unanswerable: {excluded_count}")
    print(f"Top K: {args.top_k}")

    print(
        f"Combinations: "
        f"{len(parameter_combinations)}"
    )

    first_candidate_k, first_rrf_k = (
        parameter_combinations[0]
    )

    retriever = HybridRetriever(
        dense_backend=args.dense_backend,
        candidate_k=first_candidate_k,
        rrf_k=first_rrf_k,
    )

    # Warm-up
    print("\n=== Warm-up ===")

    retriever.search(
        question=questions[0]["question"],
        translation_id=questions[0]["translation_id"],
        k=args.top_k,
    )

    evaluations = []

    total_start_time = time.perf_counter()

    for candidate_k, rrf_k in parameter_combinations:

        evaluation = evaluate_parameters(
            retriever=retriever,
            questions=questions,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            top_k=args.top_k,
        )

        evaluation["dense_backend"] = args.dense_backend
        evaluations.append(evaluation)

        print_summary(evaluation)

    total_elapsed = (
        time.perf_counter() - total_start_time
    )

    ranked_evaluations = rank_evaluations(
        evaluations
    )

    best_evaluation = ranked_evaluations[0]

    if args.grid_search:

        print("\n" + "=" * 100)
        print("=== Grid Search Comparison ===")
        print("=" * 100)

        print_comparison(evaluations)

        print("\n=== Top 10 Parameter Combinations ===")

        print_comparison(
            ranked_evaluations[:10]
        )

        print("\n=== Best Parameter Combination ===")

        print_summary(best_evaluation)

    print_category_comparison(
        best_evaluation
    )

    print_failed_questions(
        best_evaluation
    )

    print_partial_coverage_questions(
        best_evaluation
    )

    print("\n=== Execution Summary ===")

    print(f"Split: {args.split}")
    print(f"Dense Backend: {args.dense_backend}")
    print(f"Questions: {len(questions)}")
    print(f"Combinations: {len(evaluations)}")

    print(
        f"Total Searches: "
        f"{len(questions) * len(evaluations)}"
    )

    print(
        f"Total Evaluation Time: "
        f"{total_elapsed:.2f}s"
    )

    save_evaluation_results(
        args=args,
        evaluations=evaluations,
        best_evaluation=best_evaluation,
        excluded_count=excluded_count,
        total_elapsed=total_elapsed,
        dataset_hash=dataset_hash,
    )


if __name__ == "__main__":
    main()