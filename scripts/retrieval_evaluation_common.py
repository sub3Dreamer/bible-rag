import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from app.ingestion.loader import load_jsonl

QUESTIONS_PATH = Path(__file__).resolve().parents[1] / "data/evaluation/questions.jsonl"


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
