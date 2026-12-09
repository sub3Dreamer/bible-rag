def is_relevant(
    passage: dict,
    relevant_verses: list[dict],
) -> bool:
    """검색된 청크가 정답 구절 범위와 겹치는지 확인한다."""

    for relevant in relevant_verses:
        if passage["book_id"] != relevant["book_id"]:
            continue

        if passage["chapter"] != relevant["chapter"]:
            continue

        # 두 구절 범위가 겹치는지 확인
        overlaps = (
            passage["start_verse"] <= relevant["end_verse"]
            and passage["end_verse"] >= relevant["start_verse"]
        )

        if overlaps:
            return True

    return False


def collect_verse_ids(
    passages: list[dict],
) -> set[tuple[str, int, int]]:
    """구절 범위를 개별 구절 식별자 집합으로 변환한다."""

    verse_ids = set()

    for passage in passages:
        for verse in range(
            passage["start_verse"],
            passage["end_verse"] + 1,
        ):
            verse_ids.add(
                (
                    passage["book_id"],
                    passage["chapter"],
                    verse,
                )
            )

    return verse_ids


def calculate_verse_recall(
    passages: list[dict],
    relevant_verses: list[dict],
) -> float:
    """전체 정답 구절 중 실제 검색된 구절의 비율을 계산한다."""

    expected_verse_ids = collect_verse_ids(
        relevant_verses
    )

    if not expected_verse_ids:
        return 0.0

    retrieved_verse_ids = collect_verse_ids(
        passages
    )

    matched_verse_ids = (
        expected_verse_ids & retrieved_verse_ids
    )

    return (
        len(matched_verse_ids)
        / len(expected_verse_ids)
    )


def evaluate_question(
    passages: list[dict],
    relevant_verses: list[dict],
) -> dict:
    """한 질문에 대한 검색 품질을 평가한다."""

    relevant_flags = [
        is_relevant(passage, relevant_verses)
        for passage in passages
    ]

    # Hit@K: 정답이 하나라도 포함됐는가?
    hit = int(any(relevant_flags))

    # Reciprocal Rank: 첫 번째 정답의 역순위
    reciprocal_rank = 0.0

    for rank, relevant in enumerate(
        relevant_flags, start=1
    ):
        if relevant:
            reciprocal_rank = 1.0 / rank
            break

    # Range Recall@K: 검색된 정답 범위의 비율
    matched = set()

    for passage in passages:
        for index, relevant in enumerate(
            relevant_verses
        ):
            if is_relevant(passage, [relevant]):
                matched.add(index)

    recall = (
        len(matched) / len(relevant_verses)
        if relevant_verses else 0.0
    )

    # Verse Recall@K: 검색된 개별 정답 구절의 비율
    verse_recall = calculate_verse_recall(
        passages=passages,
        relevant_verses=relevant_verses,
    )

    return {
        "hit": hit,
        "reciprocal_rank": reciprocal_rank,
        "recall": recall,
        "verse_recall": verse_recall,
    }