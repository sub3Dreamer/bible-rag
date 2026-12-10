import argparse

from app.rag.evaluator import normalize_relevant_groups

import sqlite3

from collections import Counter
from contextlib import closing
from pathlib import Path

from app.ingestion.loader import load_jsonl


ROOT_DIR = Path(__file__).resolve().parents[1]

DB_PATH = ROOT_DIR / "data" / "bible.db"
QUESTIONS_PATH = (
    ROOT_DIR / "data" / "evaluation" / "questions.jsonl"
)

VALID_CATEGORIES = {
    "direct_quote",
    "reference_lookup",
    "semantic",
    "narrative",
    "parable",
    "theological",
    "multi_passage",
    "unanswerable",
}

VALID_SPLITS = {"dev", "test"}

def parse_args() -> argparse.Namespace:
    """평가 데이터셋 검증 옵션을 파싱한다."""

    parser = argparse.ArgumentParser(
        description="Bible RAG 평가 데이터셋 검증"
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=QUESTIONS_PATH,
        help="검증할 평가 데이터셋 파일 경로",
    )

    return parser.parse_args()


def validate_verse_range(
    conn: sqlite3.Connection,
    translation_id: str,
    relevant: dict,
) -> list[str]:
    """정답 구절 범위가 실제 성경 DB에 존재하는지 검증한다."""

    errors = []

    book_id = relevant.get("book_id")
    chapter = relevant.get("chapter")
    start_verse = relevant.get("start_verse")
    end_verse = relevant.get("end_verse")

    if not isinstance(book_id, str) or not book_id.strip():
        return ["유효하지 않은 book_id"]

    if any(
        type(value) is not int
        for value in (chapter, start_verse, end_verse)
    ):
        return ["장절 정보는 정수여야 합니다."]

    if chapter < 1 or start_verse < 1:
        return ["장과 시작절은 1 이상이어야 합니다."]

    if end_verse < start_verse:
        return ["종료절이 시작절보다 작습니다."]

    rows = conn.execute(
        """
        SELECT verse
        FROM verses
        WHERE translation_id = ?
          AND book_id = ?
          AND chapter = ?
          AND verse BETWEEN ? AND ?
        ORDER BY verse
        """,
        (
            translation_id,
            book_id,
            chapter,
            start_verse,
            end_verse,
        ),
    ).fetchall()

    expected_verses = set(
        range(start_verse, end_verse + 1)
    )

    actual_verses = {
        row[0] for row in rows
    }

    missing_verses = (
        expected_verses - actual_verses
    )

    if missing_verses:
        errors.append(
            f"{translation_id}:{book_id}:"
            f"{chapter}:{start_verse}-{end_verse} "
            f"| 존재하지 않는 구절: "
            f"{sorted(missing_verses)}"
        )

    return errors


def get_relevant_groups(
    item: dict,
) -> list[list[dict]]:
    """v2/v3 정답 데이터를 공통 그룹 구조로 변환한다."""

    has_verses = "relevant_verses" in item
    has_groups = "relevant_groups" in item

    if has_verses == has_groups:
        raise ValueError(
            "relevant_verses 또는 relevant_groups 중 "
            "하나만 존재해야 합니다."
        )

    if has_verses:
        relevant_verses = item["relevant_verses"]

        if not isinstance(relevant_verses, list):
            raise ValueError(
                "relevant_verses는 list여야 합니다."
            )

        return normalize_relevant_groups(
            relevant_verses=relevant_verses,
        )

    relevant_groups = item["relevant_groups"]

    if not isinstance(relevant_groups, list):
        raise ValueError(
            "relevant_groups는 list여야 합니다."
        )

    for index, group in enumerate(
        relevant_groups, start=1
    ):
        if not isinstance(group, list):
            raise ValueError(
                f"정답 그룹 {index}: list가 아닙니다."
            )

    return normalize_relevant_groups(
        relevant_groups=relevant_groups,
    )


def validate_relevant_groups(
    conn: sqlite3.Connection,
    translation_id: str,
    relevant_groups: list[list[dict]],
    translation_valid: bool,
) -> list[str]:
    """정답 그룹의 구조, 중복 및 실제 구절 존재 여부를 검증한다."""

    errors = []
    seen_groups = set()

    for group_index, group in enumerate(
        relevant_groups, start=1
    ):
        seen_ranges = set()
        group_valid = True

        for range_index, relevant in enumerate(
            group, start=1
        ):
            prefix = (
                f"정답 그룹 {group_index}, "
                f"범위 {range_index}"
            )

            if not isinstance(relevant, dict):
                errors.append(
                    f"{prefix}: dict가 아닙니다."
                )
                group_valid = False
                continue

            if not translation_valid:
                group_valid = False
                continue

            range_errors = validate_verse_range(
                conn=conn,
                translation_id=translation_id,
                relevant=relevant,
            )

            if range_errors:
                errors.extend(
                    f"{prefix}: {error}"
                    for error in range_errors
                )

                group_valid = False
                continue

            range_key = (
                relevant["book_id"],
                relevant["chapter"],
                relevant["start_verse"],
                relevant["end_verse"],
            )

            if range_key in seen_ranges:
                errors.append(
                    f"{prefix}: 중복 정답 범위 "
                    f"{range_key}"
                )

                group_valid = False

            seen_ranges.add(range_key)

        if not group_valid:
            continue

        # 그룹 내부의 정답 범위 순서와 무관하게 중복 확인
        group_key = frozenset(seen_ranges)

        if group_key in seen_groups:
            errors.append(
                f"정답 그룹 {group_index}: "
                "동일한 정답 그룹이 이미 존재합니다."
            )

        seen_groups.add(group_key)

    return errors



def validate_question(
    conn: sqlite3.Connection,
    item: dict,
    seen_ids: set,
    seen_questions: set,
    valid_translations: set,
) -> list[str]:
    """개별 평가 질문의 구조와 정답 데이터를 검증한다."""

    errors = []

    question_id = item.get("id")
    question = item.get("question")
    translation_id = item.get("translation_id")
    category = item.get("category")
    split = item.get("split")
    answerable = item.get("answerable")

    # 질문 ID 검증
    if not isinstance(question_id, str) or not question_id.strip():
        errors.append("유효하지 않은 질문 ID")

    elif question_id in seen_ids:
        errors.append(f"중복 질문 ID: {question_id}")

    else:
        seen_ids.add(question_id)

    # 질문 내용 검증
    if not isinstance(question, str) or not question.strip():
        errors.append("질문 내용이 비어 있습니다.")

    else:
        normalized_question = "".join(question.split())

        if normalized_question in seen_questions:
            errors.append("중복 질문")

        else:
            seen_questions.add(normalized_question)

    # 번역본 검증
    translation_valid = (
        isinstance(translation_id, str)
        and translation_id in valid_translations
    )

    if not translation_valid:
        errors.append(
            f"존재하지 않는 번역본: {translation_id}"
        )

    # 카테고리 검증
    if (
        not isinstance(category, str)
        or category not in VALID_CATEGORIES
    ):
        errors.append(
            f"유효하지 않은 category: {category}"
        )

    # 데이터셋 분류 검증
    if (
        not isinstance(split, str)
        or split not in VALID_SPLITS
    ):
        errors.append(
            f"유효하지 않은 split: {split}"
        )

    # 답변 가능 여부 검증
    if type(answerable) is not bool:
        errors.append(
            "answerable은 bool이어야 합니다."
        )

    # v2/v3 정답 구조 검증 및 정규화
    try:
        relevant_groups = get_relevant_groups(item)

    except ValueError as exc:
        errors.append(str(exc))
        return errors

    # 답변 가능 여부와 정답 데이터의 일관성 검증
    if answerable is True:
        if not relevant_groups:
            errors.append(
                "답변 가능한 질문에 정답 그룹이 없습니다."
            )

        if category == "unanswerable":
            errors.append(
                "category와 answerable이 일치하지 않습니다."
            )

    elif answerable is False:
        if relevant_groups:
            errors.append(
                "답변 불가능한 질문에 정답 그룹이 있습니다."
            )

        if category != "unanswerable":
            errors.append(
                "category와 answerable이 일치하지 않습니다."
            )

    # 정답 그룹 및 실제 성경 구절 검증
    errors.extend(
        validate_relevant_groups(
            conn=conn,
            translation_id=translation_id,
            relevant_groups=relevant_groups,
            translation_valid=translation_valid,
        )
    )

    return errors



def main():

    args = parse_args()

    dataset_path = args.dataset

    if not dataset_path.is_absolute():
        dataset_path = ROOT_DIR / dataset_path

    dataset_path = dataset_path.resolve()

    if not DB_PATH.is_file():
        raise FileNotFoundError(
            f"성경 DB 파일을 찾을 수 없습니다: {DB_PATH}"
        )

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"평가 데이터 파일을 찾을 수 없습니다: "
            f"{dataset_path}"
        )

    questions = load_jsonl(str(dataset_path))

    if not questions:
        raise ValueError("평가 질문이 없습니다.")

    seen_ids = set()
    seen_questions = set()

    category_counts = Counter()
    split_counts = Counter()
    answerable_counts = Counter()
    schema_counts = Counter()

    passed_count = 0
    failed_count = 0

    total_group_count = 0
    total_range_count = 0

    alternative_answer_count = 0
    composite_answer_count = 0

    print("=== Evaluation Dataset Validation ===")
    print(f"Database: {DB_PATH}")
    print(f"Dataset: {dataset_path}")
    print(f"Total Questions: {len(questions)}")
    print("=" * 70)

    # 읽기 전용 모드로 DB 연결
    db_uri = f"{DB_PATH.as_uri()}?mode=ro"

    with closing(
        sqlite3.connect(db_uri, uri=True)
    ) as conn:

        valid_translations = {
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT translation_id FROM verses"
            )
        }

        for index, item in enumerate(
            questions, start=1
        ):
            if not isinstance(item, dict):
                failed_count += 1

                print(
                    f"[FAIL] Row {index}: "
                    "dict가 아닙니다."
                )

                continue

            errors = validate_question(
                conn=conn,
                item=item,
                seen_ids=seen_ids,
                seen_questions=seen_questions,
                valid_translations=valid_translations,
            )

            question_id = item.get(
                "id", "UNKNOWN"
            )

            if errors:
                failed_count += 1

                print(f"[FAIL] {question_id}")

                for error in errors:
                    print(f"  - {error}")

                continue

            passed_count += 1

            category_counts[item["category"]] += 1
            split_counts[item["split"]] += 1
            answerable_counts[item["answerable"]] += 1

            schema = (
                "v3"
                if "relevant_groups" in item
                else "v2"
            )

            schema_counts[schema] += 1

            relevant_groups = get_relevant_groups(
                item
            )

            group_count = len(relevant_groups)

            range_count = sum(
                len(group)
                for group in relevant_groups
            )

            total_group_count += group_count
            total_range_count += range_count

            # 대체 정답: OR 그룹이 2개 이상인 질문
            if group_count > 1:
                alternative_answer_count += 1

            # 복합 정답: AND 범위가 2개 이상인 그룹 존재
            if any(
                len(group) > 1
                for group in relevant_groups
            ):
                composite_answer_count += 1

            print(
                f"[PASS] {question_id} | "
                f"{item['category']} | "
                f"{item['split']} | "
                f"Groups={group_count} | "
                f"Ranges={range_count}"
            )

    # 카테고리별 통계
    print("\n=== Category Distribution ===")

    for category, count in sorted(
        category_counts.items()
    ):
        print(f"{category:20}: {count}")

    # Dev / Test 통계
    print("\n=== Split Distribution ===")

    for split, count in sorted(
        split_counts.items()
    ):
        print(f"{split:20}: {count}")

    # 답변 가능 여부 통계
    print("\n=== Answerability Distribution ===")

    print(
        f"Answerable:   "
        f"{answerable_counts[True]}"
    )

    print(
        f"Unanswerable: "
        f"{answerable_counts[False]}"
    )

    # 데이터셋 구조 통계
    print("\n=== Schema Distribution ===")

    for schema, count in sorted(
        schema_counts.items()
    ):
        print(f"{schema:20}: {count}")

    # 정답 그룹 통계
    print("\n=== Relevant Group Statistics ===")

    print(
        f"Total Relevant Groups: "
        f"{total_group_count}"
    )

    print(
        f"Total Relevant Ranges: "
        f"{total_range_count}"
    )

    print(
        f"Alternative Answer Questions: "
        f"{alternative_answer_count}"
    )

    print(
        f"Composite Answer Questions: "
        f"{composite_answer_count}"
    )

    # 최종 검증 결과
    print("\n=== Validation Summary ===")

    print(f"Total:  {len(questions)}")
    print(f"Passed: {passed_count}")
    print(f"Failed: {failed_count}")

    if failed_count > 0:
        print("Result: FAILED")
        raise SystemExit(1)

    print("Result: SUCCESS")


if __name__ == "__main__":
    main()