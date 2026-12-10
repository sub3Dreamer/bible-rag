import pytest

from app.rag.evaluator import (
    is_relevant,
    collect_verse_ids,
    calculate_verse_recall,
    evaluate_question,
    calculate_range_recall,
    normalize_relevant_groups,
)


def make_passage(
    book_id: str,
    chapter: int,
    start_verse: int,
    end_verse: int,
) -> dict:
    """테스트용 구절 범위 데이터를 생성한다."""

    return {
        "book_id": book_id,
        "chapter": chapter,
        "start_verse": start_verse,
        "end_verse": end_verse,
    }


# ==================================================
# is_relevant 테스트
# ==================================================


def test_is_relevant_exact_match():
    passage = make_passage("PSA", 23, 1, 5)
    relevant = [make_passage("PSA", 23, 1, 5)]

    assert is_relevant(passage, relevant) is True


def test_is_relevant_partial_overlap():
    passage = make_passage("PSA", 23, 1, 5)
    relevant = [make_passage("PSA", 23, 4, 6)]

    assert is_relevant(passage, relevant) is True


def test_is_relevant_boundary_overlap():
    passage = make_passage("LUK", 15, 11, 15)
    relevant = [make_passage("LUK", 15, 15, 20)]

    assert is_relevant(passage, relevant) is True


def test_is_relevant_no_overlap():
    passage = make_passage("LUK", 15, 1, 10)
    relevant = [make_passage("LUK", 15, 11, 32)]

    assert is_relevant(passage, relevant) is False


def test_is_relevant_different_book():
    passage = make_passage("MAT", 15, 11, 15)
    relevant = [make_passage("LUK", 15, 11, 15)]

    assert is_relevant(passage, relevant) is False


def test_is_relevant_different_chapter():
    passage = make_passage("LUK", 14, 11, 15)
    relevant = [make_passage("LUK", 15, 11, 15)]

    assert is_relevant(passage, relevant) is False


def test_is_relevant_empty_relevant_verses():
    passage = make_passage("PSA", 23, 1, 5)

    assert is_relevant(passage, []) is False


# ==================================================
# collect_verse_ids 테스트
# ==================================================


def test_collect_verse_ids():
    passages = [
        make_passage("GEN", 1, 1, 3),
    ]

    result = collect_verse_ids(passages)

    expected = {
        ("GEN", 1, 1),
        ("GEN", 1, 2),
        ("GEN", 1, 3),
    }

    assert result == expected


def test_collect_verse_ids_remove_duplicates():
    passages = [
        make_passage("GEN", 1, 1, 5),
        make_passage("GEN", 1, 3, 7),
    ]

    result = collect_verse_ids(passages)

    assert len(result) == 7


def test_collect_verse_ids_different_books_and_chapters():
    passages = [
        make_passage("GEN", 1, 1, 1),
        make_passage("GEN", 2, 1, 1),
        make_passage("EXO", 1, 1, 1),
    ]

    result = collect_verse_ids(passages)

    assert len(result) == 3


def test_collect_verse_ids_empty():
    assert collect_verse_ids([]) == set()


# ==================================================
# calculate_verse_recall 테스트
# ==================================================


def test_calculate_verse_recall_full():
    passages = [
        make_passage("PSA", 23, 1, 5),
        make_passage("PSA", 23, 6, 6),
    ]

    relevant = [
        make_passage("PSA", 23, 1, 6),
    ]

    result = calculate_verse_recall(
        passages,
        relevant,
    )

    assert result == pytest.approx(1.0)


def test_calculate_verse_recall_partial():
    passages = [
        make_passage("LUK", 15, 11, 15),
    ]

    relevant = [
        make_passage("LUK", 15, 11, 32),
    ]

    result = calculate_verse_recall(
        passages,
        relevant,
    )

    assert result == pytest.approx(5 / 22)


def test_calculate_verse_recall_overlapping_chunks():
    passages = [
        make_passage("GEN", 1, 1, 5),
        make_passage("GEN", 1, 3, 8),
    ]

    relevant = [
        make_passage("GEN", 1, 1, 10),
    ]

    result = calculate_verse_recall(
        passages,
        relevant,
    )

    assert result == pytest.approx(0.8)


def test_calculate_verse_recall_no_match():
    passages = [
        make_passage("MAT", 1, 1, 5),
    ]

    relevant = [
        make_passage("GEN", 1, 1, 5),
    ]

    result = calculate_verse_recall(
        passages,
        relevant,
    )

    assert result == pytest.approx(0.0)


def test_calculate_verse_recall_empty_relevant():
    passages = [
        make_passage("GEN", 1, 1, 5),
    ]

    result = calculate_verse_recall(
        passages,
        [],
    )

    assert result == pytest.approx(0.0)


# ==================================================
# evaluate_question 통합 평가 로직 테스트
# ==================================================


def test_evaluate_question_perfect():
    passages = [
        make_passage("PSA", 23, 1, 5),
        make_passage("PSA", 23, 6, 6),
    ]

    relevant = [
        make_passage("PSA", 23, 1, 6),
    ]

    result = evaluate_question(
        passages,
        relevant,
    )

    assert result["hit"] == 1
    assert result["reciprocal_rank"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1.0)
    assert result["verse_recall"] == pytest.approx(1.0)


def test_evaluate_question_second_rank():
    passages = [
        make_passage("PSA", 22, 1, 5),
        make_passage("PSA", 23, 1, 5),
    ]

    relevant = [
        make_passage("PSA", 23, 1, 5),
    ]

    result = evaluate_question(
        passages,
        relevant,
    )

    assert result["hit"] == 1
    assert result["reciprocal_rank"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(1.0)
    assert result["verse_recall"] == pytest.approx(1.0)


def test_evaluate_question_partial_coverage():
    passages = [
        make_passage("LUK", 15, 11, 15),
    ]

    relevant = [
        make_passage("LUK", 15, 11, 32),
    ]

    result = evaluate_question(
        passages,
        relevant,
    )

    assert result["hit"] == 1
    assert result["reciprocal_rank"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1.0)
    assert result["verse_recall"] == pytest.approx(5 / 22)


def test_evaluate_question_multiple_relevant_ranges():
    passages = [
        make_passage("ROM", 1, 16, 20),
    ]

    relevant = [
        make_passage("HAB", 2, 4, 4),
        make_passage("ROM", 1, 17, 17),
    ]

    result = evaluate_question(
        passages,
        relevant,
    )

    assert result["hit"] == 1
    assert result["reciprocal_rank"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(0.5)
    assert result["verse_recall"] == pytest.approx(0.5)


def test_evaluate_question_overlapping_chunks():
    passages = [
        make_passage("GEN", 1, 1, 5),
        make_passage("GEN", 1, 3, 8),
    ]

    relevant = [
        make_passage("GEN", 1, 1, 10),
    ]

    result = evaluate_question(
        passages,
        relevant,
    )

    assert result["hit"] == 1
    assert result["reciprocal_rank"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1.0)
    assert result["verse_recall"] == pytest.approx(0.8)


def test_evaluate_question_no_match():
    passages = [
        make_passage("MAT", 1, 1, 5),
    ]

    relevant = [
        make_passage("GEN", 1, 1, 5),
    ]

    result = evaluate_question(
        passages,
        relevant,
    )

    assert result["hit"] == 0
    assert result["reciprocal_rank"] == pytest.approx(0.0)
    assert result["recall"] == pytest.approx(0.0)
    assert result["verse_recall"] == pytest.approx(0.0)


def test_evaluate_question_empty_passages():
    relevant = [
        make_passage("GEN", 1, 1, 5),
    ]

    result = evaluate_question(
        [],
        relevant,
    )

    assert result["hit"] == 0
    assert result["reciprocal_rank"] == pytest.approx(0.0)
    assert result["recall"] == pytest.approx(0.0)
    assert result["verse_recall"] == pytest.approx(0.0)


def test_evaluate_question_empty_relevant_verses():
    passages = [
        make_passage("GEN", 1, 1, 5),
    ]

    result = evaluate_question(
        passages,
        [],
    )

    assert result["hit"] == 0
    assert result["reciprocal_rank"] == pytest.approx(0.0)
    assert result["recall"] == pytest.approx(0.0)
    assert result["verse_recall"] == pytest.approx(0.0)


# ============================================================
# Gold Standard v3 - Group-based Evaluation Tests
# ============================================================


def make_verse_range(
    book_id: str,
    chapter: int,
    start_verse: int,
    end_verse: int,
) -> dict:
    """테스트용 구절 범위 데이터를 생성한다."""

    return {
        "book_id": book_id,
        "chapter": chapter,
        "start_verse": start_verse,
        "end_verse": end_verse,
    }


# ------------------------------------------------------------
# Range Recall
# ------------------------------------------------------------


def test_calculate_range_recall_partial():
    passages = [
        make_verse_range("GEN", 1, 1, 5),
    ]

    relevant_verses = [
        make_verse_range("GEN", 1, 1, 5),
        make_verse_range("GEN", 2, 1, 3),
    ]

    result = calculate_range_recall(
        passages,
        relevant_verses,
    )

    assert result == pytest.approx(0.5)


def test_calculate_range_recall_empty():
    passages = [
        make_verse_range("GEN", 1, 1, 5),
    ]

    assert calculate_range_recall(
        passages,
        [],
    ) == 0.0


# ------------------------------------------------------------
# Relevant Group Normalization
# ------------------------------------------------------------


def test_normalize_relevant_groups_v2():
    relevant_verses = [
        make_verse_range("GEN", 1, 1, 5),
        make_verse_range("GEN", 2, 1, 3),
    ]

    result = normalize_relevant_groups(
        relevant_verses=relevant_verses,
    )

    assert result == [relevant_verses]


def test_normalize_relevant_groups_v3():
    relevant_groups = [
        [make_verse_range("EPH", 4, 32, 32)],
        [make_verse_range("COL", 3, 13, 13)],
    ]

    result = normalize_relevant_groups(
        relevant_groups=relevant_groups,
    )

    assert result == relevant_groups


def test_normalize_relevant_groups_both_arguments():
    with pytest.raises(ValueError):
        normalize_relevant_groups(
            relevant_verses=[],
            relevant_groups=[],
        )


def test_normalize_relevant_groups_no_arguments():
    with pytest.raises(ValueError):
        normalize_relevant_groups()


def test_normalize_relevant_groups_empty_inner_group():
    with pytest.raises(ValueError):
        normalize_relevant_groups(
            relevant_groups=[[]],
        )


# ------------------------------------------------------------
# OR Group Evaluation
# ------------------------------------------------------------


def test_evaluate_question_or_group_full_match():
    passages = [
        make_verse_range("COL", 3, 11, 15),
    ]

    relevant_groups = [
        [make_verse_range("EPH", 4, 32, 32)],
        [make_verse_range("COL", 3, 13, 13)],
        [make_verse_range("MAT", 6, 14, 15)],
    ]

    result = evaluate_question(
        passages=passages,
        relevant_groups=relevant_groups,
    )

    assert result["hit"] == 1
    assert result["reciprocal_rank"] == 1.0
    assert result["recall"] == 1.0
    assert result["verse_recall"] == 1.0
    assert result["full_coverage"] == 1


def test_evaluate_question_or_group_second_rank():
    passages = [
        make_verse_range("GEN", 1, 1, 5),
        make_verse_range("MAT", 6, 11, 15),
    ]

    relevant_groups = [
        [make_verse_range("EPH", 4, 32, 32)],
        [make_verse_range("MAT", 6, 14, 15)],
    ]

    result = evaluate_question(
        passages=passages,
        relevant_groups=relevant_groups,
    )

    assert result["hit"] == 1
    assert result["reciprocal_rank"] == 0.5
    assert result["recall"] == 1.0
    assert result["verse_recall"] == 1.0
    assert result["full_coverage"] == 1


# ------------------------------------------------------------
# AND Group Evaluation
# ------------------------------------------------------------


def test_evaluate_question_and_group_full_match():
    passages = [
        make_verse_range("GEN", 1, 1, 5),
        make_verse_range("GEN", 2, 1, 3),
    ]

    relevant_groups = [
        [
            make_verse_range("GEN", 1, 1, 5),
            make_verse_range("GEN", 2, 1, 3),
        ],
    ]

    result = evaluate_question(
        passages=passages,
        relevant_groups=relevant_groups,
    )

    assert result["hit"] == 1
    assert result["reciprocal_rank"] == 1.0
    assert result["recall"] == 1.0
    assert result["verse_recall"] == 1.0
    assert result["full_coverage"] == 1


def test_evaluate_question_and_group_partial_match():
    passages = [
        make_verse_range("GEN", 1, 1, 5),
    ]

    relevant_groups = [
        [
            make_verse_range("GEN", 1, 1, 5),
            make_verse_range("GEN", 2, 1, 3),
        ],
    ]

    result = evaluate_question(
        passages=passages,
        relevant_groups=relevant_groups,
    )

    assert result["hit"] == 1
    assert result["reciprocal_rank"] == 1.0
    assert result["recall"] == pytest.approx(0.5)
    assert result["verse_recall"] == pytest.approx(5 / 8)
    assert result["full_coverage"] == 0


# ------------------------------------------------------------
# AND + OR Group Evaluation
# ------------------------------------------------------------


def test_evaluate_question_mixed_group_full_match():
    passages = [
        make_verse_range("MRK", 4, 3, 9),
        make_verse_range("MRK", 4, 14, 20),
    ]

    relevant_groups = [
        [
            make_verse_range("MAT", 13, 3, 9),
            make_verse_range("MAT", 13, 18, 23),
        ],
        [
            make_verse_range("MRK", 4, 3, 9),
            make_verse_range("MRK", 4, 14, 20),
        ],
    ]

    result = evaluate_question(
        passages=passages,
        relevant_groups=relevant_groups,
    )

    assert result["hit"] == 1
    assert result["reciprocal_rank"] == 1.0
    assert result["recall"] == 1.0
    assert result["verse_recall"] == 1.0
    assert result["full_coverage"] == 1


def test_evaluate_question_mixed_group_cross_match():
    passages = [
        make_verse_range("MAT", 13, 3, 9),
        make_verse_range("MRK", 4, 14, 20),
    ]

    relevant_groups = [
        [
            make_verse_range("MAT", 13, 3, 9),
            make_verse_range("MAT", 13, 18, 23),
        ],
        [
            make_verse_range("MRK", 4, 3, 9),
            make_verse_range("MRK", 4, 14, 20),
        ],
    ]

    result = evaluate_question(
        passages=passages,
        relevant_groups=relevant_groups,
    )

    assert result["hit"] == 1
    assert result["reciprocal_rank"] == 1.0
    assert result["recall"] == pytest.approx(0.5)
    assert result["verse_recall"] == pytest.approx(7 / 13)
    assert result["full_coverage"] == 0


# ------------------------------------------------------------
# Full Coverage
# ------------------------------------------------------------


def test_evaluate_question_full_coverage_partial_verse():
    passages = [
        make_verse_range("PSA", 23, 1, 5),
    ]

    relevant_groups = [
        [make_verse_range("PSA", 23, 1, 6)],
    ]

    result = evaluate_question(
        passages=passages,
        relevant_groups=relevant_groups,
    )

    assert result["hit"] == 1
    assert result["recall"] == 1.0
    assert result["verse_recall"] == pytest.approx(5 / 6)
    assert result["full_coverage"] == 0


# ------------------------------------------------------------
# Empty Data
# ------------------------------------------------------------


def test_evaluate_question_groups_empty_passages():
    relevant_groups = [
        [make_verse_range("GEN", 1, 1, 5)],
    ]

    result = evaluate_question(
        passages=[],
        relevant_groups=relevant_groups,
    )

    assert result["hit"] == 0
    assert result["reciprocal_rank"] == 0.0
    assert result["recall"] == 0.0
    assert result["verse_recall"] == 0.0
    assert result["full_coverage"] == 0


def test_evaluate_question_empty_relevant_groups():
    passages = [
        make_verse_range("GEN", 1, 1, 5),
    ]

    result = evaluate_question(
        passages=passages,
        relevant_groups=[],
    )

    assert result["hit"] == 0
    assert result["reciprocal_rank"] == 0.0
    assert result["recall"] == 0.0
    assert result["verse_recall"] == 0.0
    assert result["full_coverage"] == 0