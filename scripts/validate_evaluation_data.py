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
    relevant_verses = item.get("relevant_verses")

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
        errors.append("answerable은 bool이어야 합니다.")

    # 정답 구절 자료형 검증
    if not isinstance(relevant_verses, list):
        errors.append("relevant_verses는 list여야 합니다.")
        return errors

    # 답변 가능 여부와 정답 데이터의 일관성 검증
    if answerable is True:
        if not relevant_verses:
            errors.append("답변 가능한 질문에 정답 구절이 없습니다.")

        if category == "unanswerable":
            errors.append("category와 answerable이 일치하지 않습니다.")

    elif answerable is False:
        if relevant_verses:
            errors.append("답변 불가능한 질문에 정답 구절이 있습니다.")

        if category != "unanswerable":
            errors.append("category와 answerable이 일치하지 않습니다.")

    # 정답 구절 범위 검증
    seen_ranges = set()

    for index, relevant in enumerate(relevant_verses):

        if not isinstance(relevant, dict):
            errors.append(
                f"정답 범위 {index + 1}: dict가 아닙니다."
            )
            continue

        if translation_valid:
            range_errors = validate_verse_range(
                conn=conn,
                translation_id=translation_id,
                relevant=relevant,
            )

            errors.extend(range_errors)

            if not range_errors:
                range_key = (
                    relevant["book_id"],
                    relevant["chapter"],
                    relevant["start_verse"],
                    relevant["end_verse"],
                )

                if range_key in seen_ranges:
                    errors.append(
                        f"중복 정답 범위: {range_key}"
                    )

                seen_ranges.add(range_key)

    return errors


def main():

    if not DB_PATH.is_file():
        raise FileNotFoundError(
            f"성경 DB 파일을 찾을 수 없습니다: {DB_PATH}"
        )

    if not QUESTIONS_PATH.is_file():
        raise FileNotFoundError(
            f"평가 데이터 파일을 찾을 수 없습니다: "
            f"{QUESTIONS_PATH}"
        )

    questions = load_jsonl(str(QUESTIONS_PATH))

    if not questions:
        raise ValueError("평가 질문이 없습니다.")

    seen_ids = set()
    seen_questions = set()

    category_counts = Counter()
    split_counts = Counter()
    answerable_counts = Counter()

    passed_count = 0
    failed_count = 0

    print("=== Evaluation Dataset Validation ===")
    print(f"Database: {DB_PATH}")
    print(f"Dataset: {QUESTIONS_PATH}")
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

        for index, item in enumerate(questions, start=1):

            if not isinstance(item, dict):
                failed_count += 1
                print(f"[FAIL] Row {index}: dict가 아닙니다.")
                continue

            errors = validate_question(
                conn=conn,
                item=item,
                seen_ids=seen_ids,
                seen_questions=seen_questions,
                valid_translations=valid_translations,
            )

            question_id = item.get("id", "UNKNOWN")

            if errors:
                failed_count += 1

                print(f"[FAIL] {question_id}")

                for error in errors:
                    print(f"  - {error}")

            else:
                passed_count += 1

                category_counts[item["category"]] += 1
                split_counts[item["split"]] += 1
                answerable_counts[item["answerable"]] += 1

                print(
                    f"[PASS] {question_id} | "
                    f"{item['category']} | "
                    f"{item['split']}"
                )

    # 카테고리별 통계
    print("\n=== Category Distribution ===")

    for category, count in sorted(category_counts.items()):
        print(f"{category:20}: {count}")

    # Dev / Test 통계
    print("\n=== Split Distribution ===")

    for split, count in sorted(split_counts.items()):
        print(f"{split:20}: {count}")

    # 답변 가능 여부 통계
    print("\n=== Answerability Distribution ===")

    print(f"Answerable:   {answerable_counts[True]}")
    print(f"Unanswerable: {answerable_counts[False]}")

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